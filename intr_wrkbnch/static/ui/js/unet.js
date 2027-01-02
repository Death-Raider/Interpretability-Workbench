// The UNet scene and its inspector (docs/PLAN_1.2.md "3D view"). Shown instead of scene.js when structure.kind === 'unet'; everything here is
// created when a UNet is loaded and thrown away when it is not (no loop, no textures, no listeners left behind).
// x = execution order, y = level (deeper = lower). Plate face = resolution (sqrt scale), thickness = channels (log, capped).
import * as THREE from '../vendor/three.module.js';
import {OrbitControls} from '../vendor/OrbitControls.js';
import {store, parseId, editClass, unitOf, stepsText, pointActions} from './store.js';
import {api, runTool} from './api.js';
import {esc, toast} from './ui.js';
import {legendPanel} from './legend.js';
import {Glow, VAE_COLOR, VAE_PARTS, VAE_LEGEND} from './scene.js';
import {decode} from './wview.js';
import {decodeF32, colorKey} from './viewkit.js';
import {heat, difference} from './dit.js';
import {textRun} from './utext.js';
import {createParts, partLook} from './parts.js';

const FOV = 35, MS = 450, PIC = 15, VK = 1.1, SEE = ['blocks', 'feature maps', 'weights'];
const HOME = new THREE.Vector3(-0.44, 0.2, 1).normalize();       // three-quarter from the front-left, like the text scene, a bit flatter: the U reads as a U
const OPEN_DIR = new THREE.Vector3(-0.45, 0.3, 1).normalize();
export const FILL = {res: '#2b3a2d', attn: '#4a3440', samp: '#43381f', io: '#2f2d2a', norm: '#2d2b28', emb: '#243540'};
export const EDGE = {res: '#8fc98f', attn: '#e0a0bd', samp: '#d9bd84', io: '#a8a296', norm: '#9d9282', emb: '#7fb8d8'};
export const MAP_RAMP = [[12, 14, 20], [30, 74, 112], [52, 148, 134], [164, 212, 112], [252, 248, 220]];
const HOT_RAMP = ['#1b1a19', '#6a4a24', '#f3c46d', '#ff6b7d'];
const KEYS = [['wheel', 'zoom to the cursor'], ['drag', 'orbit'], ['right / middle drag, WASD QE', 'pan'], ['click a unit', 'open it into its parts'], ['double-click', 'look at that spot closely'],
  ['arrows', 'move from part to part'], ['[ ]  ·  Space', 'previous / next step  ·  play'], ['Home', 'whole U'], ['Esc', 'close the last thing opened'], ['?', 'this panel']];

export const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export const reduced = matchMedia('(prefers-reduced-motion: reduce)');

/** What the step bar shows now; the inspector's feature maps follow it. */
export const uview = {step: 0, i: 0, key: '', n_steps: 0, timesteps: []};
const stepEvent = () => window.dispatchEvent(new CustomEvent('wb:unetstep'));

// ---------------------------------------------------------------- small pictures

export function ramp(t, stops) {
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1), i = Math.min(stops.length - 2, x | 0), f = x - i;
  return stops[i].map((v, k) => v + (stops[i + 1][k] - v) * f);
}
export function paint(w, h, fn) {                                       // fn(i) -> [r, g, b]
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d'), im = g.createImageData(w, h);
  for (let i = 0; i < w * h; i++) { const [r, gg, b] = fn(i); im.data.set([r, gg, b, 255], i * 4); }
  g.putImageData(im, 0, 0); return c;
}
export const diverging = (v, mx) => { const t = Math.pow(Math.min(1, Math.abs(v) / (mx || 1)), .7), [r, g, b] = v >= 0 ? [90, 190, 255] : [255, 150, 70]; return [16 + (r - 16) * t, 17 + (g - 17) * t, 20 + (b - 20) * t]; };
export function pixelTexture(canvas) {
  const t = new THREE.CanvasTexture(canvas); t.magFilter = THREE.NearestFilter; t.minFilter = THREE.LinearFilter; t.generateMipmaps = false; t.colorSpace = THREE.SRGBColorSpace; return t;
}
export const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));

// ---------------------------------------------------------------- the stage: plates, camera, framing, labels. Shared with the image VAE view (imgvae.js)

export const thickness = ch => Math.max(.5, Math.min(2.2, .35 + .45 * Math.log2(Math.max(32, ch) / 32)));
export const lineOf = (pts, color, opacity) => new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({color, transparent: true, opacity, depthWrite: false}));
export const corners = b => [b.min.x, b.max.x].flatMap(X => [b.min.y, b.max.y].flatMap(Y => [b.min.z, b.max.z].map(Z => new THREE.Vector3(X, Y, Z))));

/** o = {root, stage, canvas, labelsEl, tip, bar (bottom bar), signal, buildLabels(), pickables()} */
export function stageKit({root, stage, canvas, labelsEl, tip, bar, signal, buildLabels, pickables, onFrame}) {
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(css('--bg'));
  let glow = null; { const ex = renderer.extensions; if (ex.has('EXT_color_buffer_float') || ex.has('EXT_color_buffer_half_float')) glow = new Glow(renderer); }
  const camera = new THREE.PerspectiveCamera(FOV, 1, .5, 5000);
  camera.position.copy(HOME).multiplyScalar(200);
  scene.add(new THREE.HemisphereLight(0xf1ece2, 0x0a0a0a, 1.35));
  const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(-40, 80, 60); scene.add(sun);
  const controls = new OrbitControls(camera, canvas);
  controls.enableZoom = false; controls.minDistance = 2; controls.maxDistance = 3000;
  controls.mouseButtons = {LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.PAN};
  controls.screenSpacePanning = true; controls.panSpeed = 1.3; controls.maxPolarAngle = Math.PI * .92;
  canvas.addEventListener('pointerdown', e => { controls.enableZoom = e.pointerType === 'touch'; }, {capture: true});
  canvas.addEventListener('wheel', () => { controls.enableZoom = false; }, {capture: true});

  const cell = (() => {                                            // the text scene's perforated glass: one faint inset cell, tiled over every face
    const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d');
    g.fillStyle = '#77736c'; g.fillRect(0, 0, 64, 64); g.fillStyle = '#fff'; g.beginPath(); g.roundRect(6, 6, 52, 52, 12); g.fill();
    const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
  })();

  let need = false, tween = null, userMoved = false, dead = false;
  const requestRender = () => { if (!need && !dead) { need = true; requestAnimationFrame(frame); } };
  function frame(now) {
    need = false; if (dead) return;
    if (tween) {
      const k = tween.ms ? Math.max(0, Math.min(1, (now - tween.t0) / tween.ms)) : 1, e = k < .5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
      controls.target.lerpVectors(tween.a.t, tween.b.t, e); camera.position.lerpVectors(tween.a.p, tween.b.p, e); camera.lookAt(controls.target);
      if (k < 1) requestRender(); else tween = null;
    }
    if (glow) { try { glow.render(scene, camera); } catch (e) { glow.dispose(); glow = null; renderer.setRenderTarget(null); renderer.render(scene, camera); } } else renderer.render(scene, camera);
    placeLabels(); onFrame?.();
  }
  controls.addEventListener('change', () => { if (!tween) requestRender(); });
  const userCam = () => { tween = null; userMoved = true; };
  function flyTo(target, dist, dir) {
    const d = (dir ? dir.clone() : camera.position.clone().sub(controls.target)).normalize();
    tween = {t0: performance.now(), ms: reduced.matches ? 0 : MS, a: {t: controls.target.clone(), p: camera.position.clone()}, b: {t: target.clone(), p: target.clone().add(d.multiplyScalar(dist))}};
    requestRender();
  }

  function mat(color, extra = {}) { return new THREE.MeshStandardMaterial({color, map: cell, roughness: .55, metalness: .15, ...extra}); }
  /** A glass plate, thickness along x; sIn != sOut makes the tapered plate of a sampler. */
  function plate(t, sIn, sOut, fill, edge) {
    const g = new THREE.BoxGeometry(t, 1, 1), pos = g.attributes.position, uv = g.attributes.uv;
    for (let i = 0; i < pos.count; i++) { const s = pos.getX(i) < 0 ? sIn : sOut; pos.setXYZ(i, pos.getX(i), pos.getY(i) * s, pos.getZ(i) * s); }
    g.computeVertexNormals();
    const s = Math.max(sIn, sOut);
    for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) * Math.max(1, Math.round(s / 1.1)), uv.getY(i) * Math.max(1, Math.round(s / 1.1)));
    const m = new THREE.Mesh(g, mat(fill));
    const lines = new THREE.LineSegments(new THREE.EdgesGeometry(g, 20), new THREE.LineBasicMaterial({color: edge, transparent: true, opacity: .9}));
    m.add(lines); m.userData = {edge: lines, base: edge, fill};
    return m;
  }
  /** The picture drawn on the camera side of a plate (feature map / weights). */
  function face(m, t, s, canvasImg) {
    let f = m.userData.face;
    if (!f) {
      f = m.userData.face = new THREE.Mesh(new THREE.PlaneGeometry(s * .94, s * .94), new THREE.MeshBasicMaterial({toneMapped: false}));
      f.rotation.y = -Math.PI / 2; f.position.x = -t / 2 - .04; f.raycast = () => {}; m.add(f);
    }
    f.material.map?.dispose(); f.material.map = pixelTexture(canvasImg); f.material.needsUpdate = true; f.visible = true;
  }

  // ---------- framing
  /** Fit world points into the free part of the stage (under the toolbar, above the step bar, beside the inspector window when `beside`). */
  function framePoints(pts, dir, beside) {
    const sr = stage.getBoundingClientRect(), w = sr.width || 800, h = sr.height || 600, aspect = w / h, t = Math.tan(FOV * Math.PI / 360);
    const d = (dir ? dir.clone() : camera.position.clone().sub(controls.target)).normalize();
    const r = new THREE.Vector3(0, 1, 0).cross(d).normalize(), u = d.clone().cross(r).normalize();
    let left = 0, right = w;                                         // an inspector window over one side: use the wider rest
    let sheet = 0;                                                    // a phone: the window is a sheet along the bottom
    for (const q of beside ? [...document.querySelectorAll('.insp')].map(x => x.getBoundingClientRect()) : []) {
      if (q.width <= 0 || q.height <= 80 || q.right <= sr.left || q.left >= sr.right) continue;
      if (q.width >= w * .9) { sheet = Math.max(sheet, sr.bottom - q.top + 4); continue; }
      const l = q.left - sr.left - 10 - left, r = right - (q.right - sr.left + 10);
      if (l >= r) right = Math.min(right, Math.max(left + w * .45, q.left - sr.left - 10)); else left = Math.max(left, Math.min(right - w * .45, q.right - sr.left + 10));
    }
    const top = Math.min(h * .2, (root.querySelector('.sc-ctl').offsetHeight || 36) + 18), bot = Math.max(Math.min(h * .35, (bar.offsetHeight || 60) + 26), Math.min(h * .72, sheet));
    const cx = (left + right) / w - 1, cy = (bot - top) / h, hx = (right - left) / w * .95, hy = (1 - (top + bot) / h) * .98;     // free region in NDC: centre, half size
    const c = pts.reduce((a, p) => a.add(p), new THREE.Vector3()).divideScalar(pts.length), q = new THREE.Vector3();
    let dist = 200;
    for (let pass = 0; pass < 12; pass++) {                           // perspective: correct the centre and the distance until the picture sits in the region
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const p of pts) { q.copy(p).sub(c); const z = Math.max(1, dist - q.dot(d)), X = q.dot(r) / (z * t * aspect), Y = q.dot(u) / (z * t); x0 = Math.min(x0, X); x1 = Math.max(x1, X); y0 = Math.min(y0, Y); y1 = Math.max(y1, Y); }
      c.addScaledVector(r, (x0 + x1) / 2 * dist * t * aspect).addScaledVector(u, (y0 + y1) / 2 * dist * t);
      dist = Math.max(8, dist * Math.max((x1 - x0) / 2 / hx, (y1 - y0) / 2 / hy));
    }
    flyTo(c.addScaledVector(r, -cx * dist * t * aspect).addScaledVector(u, -cy * dist * t), dist, d);
  }

  // ---------- labels (DOM, projected; a label that would collide with a more important one is left out)
  let labels = [], labelsStale = true;
  function label(text, pos, {cls = '', prio = 1, oid = null, title = '', keep = false} = {}) {
    const node = document.createElement(oid ? 'button' : 'span');
    node.className = `sl ${cls}`; node.textContent = text; if (title) node.title = title;
    if (oid) { node.type = 'button'; node.dataset.oid = oid; node.tabIndex = -1; }
    labelsEl.append(node); labels.push({node, pos, prio, keep});
    return node;
  }
  const labelsDirty = () => { labelsStale = true; requestRender(); };
  function placeLabels() {
    if (labelsStale) { labels = []; labelsEl.textContent = ''; labelsStale = false; buildLabels(); }
    const W = stage.clientWidth, H = stage.clientHeight, v = new THREE.Vector3(), taken = [];
    const show = labels.map(l => {
      const p = l.pos(); if (!p) return {l, off: true};
      v.copy(p).project(camera);
      return {l, off: v.z > 1 || Math.abs(v.x) > 1.05 || Math.abs(v.y) > 1.05, x: (v.x + 1) / 2 * W, y: (1 - v.y) / 2 * H};
    });
    for (const s of [...show].sort((a, b) => b.l.prio - a.l.prio)) {
      const node = s.l.node; node.hidden = s.off; if (s.off) continue;
      const w = s.l.w ||= node.offsetWidth, h = s.l.h ||= node.offsetHeight, x = node.classList.contains('un-pic') || node.classList.contains('part') ? Math.max(w / 2 + 2, Math.min(W - w / 2 - 2, s.x)) : s.x;      // picture names stay on screen
      const box = [x - w / 2, s.y, x + w / 2, s.y + h];
      if (!s.l.keep && taken.some(t => box[0] < t[2] + 2 && box[2] > t[0] - 2 && box[1] < t[3] && box[3] > t[1])) { node.hidden = true; continue; }
      taken.push(box); node.style.transform = `translate(${Math.round(box[0])}px, ${Math.round(s.y)}px)`;
    }
  }

  // ---------- the pointer in the world, the wheel, the pan keys
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  ray.params.Line = {threshold: .5};
  const cast = e => { const r = canvas.getBoundingClientRect(); ndc.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1); ray.setFromCamera(ndc, camera); };
  const hitPoint = e => {
    cast(e);
    const h = ray.intersectObjects(pickables(), false)[0]; if (h) return h.point;
    return ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -controls.target.z), new THREE.Vector3());
  };
  let zoomPend = 0, zoomP = null, zoomRaf = 0;
  function zoomTick() {
    zoomRaf = 0; if (tween || dead) { zoomPend = 0; return; }
    const step = Math.abs(zoomPend) < 1e-3 ? zoomPend : zoomPend * .22; zoomPend -= step;
    const d = camera.position.distanceTo(controls.target), k = Math.max(2 / d, Math.min(3000 / d, Math.exp(step)));
    if (zoomP && Math.abs(k - 1) > 1e-6) { camera.position.sub(zoomP).multiplyScalar(k).add(zoomP); controls.target.sub(zoomP).multiplyScalar(k).add(zoomP); controls.update(); requestRender(); }
    if (Math.abs(zoomPend) > 1e-4) zoomRaf = requestAnimationFrame(zoomTick); else zoomPend = 0;
  }
  window.addEventListener('wheel', e => { if (e.target !== canvas) { zoomPend = 0; tip.hidden = true; } }, {capture: true, passive: true, signal});
  canvas.addEventListener('wheel', e => {
    e.preventDefault(); tip.hidden = true;
    let dy = e.deltaMode === 1 ? e.deltaY * 33.4 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
    if (!dy || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    userCam();
    dy = Math.max(-240, Math.min(240, dy)) * (e.ctrlKey ? 5 : 1);
    const p = hitPoint(e), dist = camera.position.distanceTo(controls.target);
    zoomP = p && p.distanceTo(camera.position) < dist * 6 ? p : controls.target.clone();
    zoomPend += dy * .0016; if (!zoomRaf) zoomRaf = requestAnimationFrame(zoomTick);
  }, {passive: false});

  function pan(k) {                                                  // WASD / QE
    const step = camera.position.distanceTo(controls.target) * .08, right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0), up = new THREE.Vector3(0, 1, 0);
    const mv = k === 'a' ? right.multiplyScalar(-step) : k === 'd' ? right.multiplyScalar(step) : up.multiplyScalar(k === 'w' || k === 'e' ? step : -step);
    userCam(); controls.target.add(mv); camera.position.add(mv); controls.update(); requestRender();
  }

  let last = '';
  const ro = new ResizeObserver(() => {
    const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h || dead) return;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); if (glow) { glow.size(); glow.strength = w < 600 ? .18 : .45; }
    const size = `${w}x${h}`, changed = size !== last;
    last = size; watcher(w, h, changed);
    if (changed) labels.forEach(l => { l.w = l.h = 0; });
    requestRender();
  });
  let watcher = () => {};
  function disposeTree(o) { o.traverse(c => { if (c.isSprite) return; c.geometry?.dispose(); for (const m of [].concat(c.material || [])) { if (m.map && m.map !== cell) m.map.dispose(); m.dispose(); } }); }

  return {renderer, scene, camera, controls, cell, plate, face, ray, cast, hitPoint, requestRender, flyTo, userCam, framePoints, label, labelsDirty, pan, disposeTree,
    get userMoved() { return userMoved; }, set userMoved(v) { userMoved = v; },
    stopFly: () => { tween = null; }, snap: () => { if (tween) tween.ms = 0; },
    watch(fn) { watcher = fn; ro.observe(stage); },
    dispose() { dead = true; ro.disconnect(); cancelAnimationFrame(zoomRaf); controls.dispose(); disposeTree(scene); cell.dispose(); glow?.dispose(); renderer.dispose(); renderer.forceContextLoss(); }};
}

/** Arrow keys move the focus along the labelled parts, left to right. */
export function arrowFocus(e, labelsEl) {
  if (!['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp'].includes(e.key)) return false;
  const vis = [...labelsEl.querySelectorAll('button:not([hidden])')].sort((a, b) => a.getBoundingClientRect().left - b.getBoundingClientRect().left);
  if (!vis.length) return false;
  e.preventDefault(); vis[Math.max(0, Math.min(vis.length - 1, vis.indexOf(document.activeElement) + (/Right|Down/.test(e.key) ? 1 : -1)))].focus({preventScroll: true});
  return true;
}

// ---------------------------------------------------------------- an opened unit: its real parts, left to right, with what is added where

export const leafs = mods => mods.flatMap(m => m.children?.length ? leafs(m.children) : [m]);
export const partLabel = p => /transformer_blocks\./.test(p) ? /\.to_([qkv])$/.exec(p)?.[1] ?? (/to_out/.test(p) ? 'out' : /net\.0/.test(p) ? 'ff in' : /net\.2$/.test(p) ? 'ff out' : /norm\d$/.test(p) ? 'norm' : p.split('.').at(-1))
  : p.replace(/^(resnet|attn|sampler)\./, '').replace(/\.0$/, '').replace('to_', '').replace('time_emb_proj', 'time emb').replace('group_norm', 'attn norm').replace('conv_shortcut', 'shortcut 1×1').replace('proj_in', 'proj in').replace('proj_out', 'proj out');

/** A text UNet's sites -> the group of an opened unit's parts they sit in. */
const SITE_GROUP = {res_out: 'res', res_neurons: 'res', attn_out: 'attn1', attn_heads: 'attn1', cross_out: 'attn2', ff_out: 'ff'};

/** What q, k and v of an opened text unit do: hover text. */
const QKV_TIP = {
  attn1: {q: 'q: each place of the picture asks what it needs', k: 'k: each place of the picture says what it offers; q · k decides which places a place looks at', v: 'v: what each place of the picture hands over to the places that look at it'},
  attn2: {q: 'q: each place of the picture asks what it needs', k: 'k: each prompt word says what it offers; q · k decides which word a place looks at', v: 'v: what each prompt word hands over to the places that look at it'},
};

/** The parts of unit i as plates in a new group of `scene`; the plates are added to `pick`. -> {i, w, group, parts, marks, k} */
export function buildParts({i, u, layer, plate, scene, pick, shift: scaleShift}) {
  const parts = leafs(layer.modules || []).filter(m => Object.keys(m.params || {}).length);
  const group = new THREE.Group(), list = [], lines = [], marks = [];
  const byName = re => parts.filter(m => re.test(m.name));
  const short = byName(/shortcut/), emb = byName(/time_emb/), qkv = byName(/to_[qkv]$|\.(query|key|value)$/), out = byName(/to_out|proj_attn/);
  const attn = parts.filter(m => m.name.startsWith('attn') && !qkv.includes(m) && !out.includes(m));
  const res = parts.filter(m => !m.name.startsWith('attn') && !short.includes(m) && !emb.includes(m));
  let x = 0;
  const line = (pts, color = '#cfc9bd', opacity = .6) => lines.push({pts: pts.map(p => new THREE.Vector3(...p)), color, opacity});
  const ring = (rx, text) => { const r = new THREE.Mesh(new THREE.TorusGeometry(.55, .09, 8, 32), new THREE.MeshBasicMaterial({color: '#e8e2d0'})); r.position.set(rx, 0, 0); r.rotation.y = -.5; group.add(r); marks.push({x: rx, y: -1.3, text}); };
  const put = (m, px, py, kind, h, w) => {
    const mesh = plate(w, h, h, FILL[kind], EDGE[kind]); mesh.position.set(px, py, 0); group.add(mesh);
    mesh.userData.oid = `mod:${i}:${m.name}`; mesh.userData.part = m; mesh.userData.t = w; mesh.userData.s = h;
    list.push({mesh, m, x: px, y: py - h / 2, group: groupOf(m.name)}); pick.push(mesh);
  };
  const text = parts.some(m => m.name.includes('.transformer_blocks.'));      // a text UNet's unit with attention
  const groupOf = name => /\.(attn1|norm1)\b/.test(name) ? 'attn1' : /\.(attn2|norm2)\b/.test(name) && name.startsWith('attn') ? 'attn2' : /\.(ff|norm3)\b/.test(name) ? 'ff' : name.startsWith('resnet') ? 'res' : 'attn';
  let tile = null;
  const words = [];
  const head = (hx, label, path, hy = 7.8) => marks.push({x: hx, y: hy, text: label, oid: `mod:${i}:${path}`});
  /** Norm, then q / k / v (or the feed-forward's two layers), each sub-block adding onto the stream. */
  const transformer = () => {
    const gap = (m, kind) => { const norm = /norm/.test(m.name), w = norm ? .35 : .9, d = /net\.2$/.test(m.name) ? 5 : 2.4; line([[x, 0, 0], [x + d, 0, 0]]); x += d; put(m, x + w / 2, 0, norm ? 'norm' : kind, norm ? 3.6 : 4.8, w); x += w; };
    const add = from => { line([[x, 0, 0], [x + 2, 0, 0]]); x += 2; ring(x, '+'); line([[from, 0, 0], [from, 6.6, 0], [x, 6.6, 0], [x, .6, 0]], EDGE.attn, .45); x += .55; };
    const own = re => attn.concat(qkv, out).filter(m => re.test(m.name));
    own(/^attn\.(norm|proj_in)$/).forEach(m => gap(m, 'attn'));
    const blocks = [...new Set(parts.map(m => /^attn\.transformer_blocks\.\d+/.exec(m.name)?.[0]).filter(Boolean))];
    for (const b of blocks) {
      for (const [a, norm, label] of [['attn1', 'norm1', 'attn1 · picture'], ['attn2', 'norm2', 'attn2 · prompt']]) {
        const mine = own(new RegExp(`^${b}\\.(${a}|${norm})(\\.|$)`)); if (!mine.length) continue;
        line([[x, 0, 0], [x + 1.4, 0, 0]]); x += 1.4; const from = x;
        mine.filter(m => m.name === `${b}.${norm}`).forEach(m => gap(m, 'attn'));
        line([[x, 0, 0], [x + 1.4, 0, 0]]); x += 1.4; const fork = x; x += 2.4;
        const three = mine.filter(m => /to_[qkv]$/.test(m.name)), cross = a === 'attn2';
        three.forEach((m, j) => {
          const y = (1 - j) * 5, fromPrompt = cross && !/to_q$/.test(m.name);
          if (fromPrompt) line([[fork, -9.4, 0], [x - .6, y, 0], [x + .6, y, 0], [x + 2.8, 0, 0]], EDGE.emb, .85);
          else line([[fork, 0, 0], [x, y, 0], [x + .6, y, 0], [x + 2.8, 0, 0]], EDGE.attn, .7);
          put(m, x + .3, y, cross && fromPrompt ? 'emb' : 'attn', 2.2, .6);
          const say = QKV_TIP[a][m.name.at(-1)]; list.at(-1).mesh.userData.tip = () => say;
        });
        if (cross) {                                                 // where the blue lines come from: the words, as the text encoder gives them
          const src = plate(.7, 2.4, 2.4, FILL.emb, EDGE.emb); src.position.set(fork - .35, -9.4, 0); group.add(src); pick.push(src); words.push(src);
          marks.push({x: fork - .35, y: -10.8, text: 'prompt words', words: true}); tile = {x: x + 1.5, y: -15};
        }
        x += 2.8;
        mine.filter(m => /to_out/.test(m.name)).forEach(m => gap(m, 'attn'));
        head((from + x) / 2, label, `${b}.${a}`, cross ? 11.4 : 7.8);
        add(from);
      }
      const ff = own(new RegExp(`^${b}\\.(ff|norm3)(\\.|$)`));
      if (ff.length) {
        line([[x, 0, 0], [x + 1.4, 0, 0]]); x += 1.4; const from = x;
        ff.sort((p, q) => /norm/.test(q.name) - /norm/.test(p.name)).forEach(m => gap(m, 'attn'));
        head((from + x) / 2, 'feed-forward', `${b}.ff`);
        add(from);
      }
    }
    own(/^attn\.proj_out$/).forEach(m => gap(m, 'attn'));
  };
  const chain = (m, kind) => {
    const norm = /norm/.test(m.name), w = norm ? .35 : .9, h = norm ? 3.6 : 4.8;
    line([[x, 0, 0], [x + 2.2, 0, 0]]); x += 2.2;
    put(m, x + w / 2, 0, norm ? 'norm' : kind, h, w); x += w;
  };
  if (u.skip_ch) { x += 1; ring(x, `concat skip · ${u.skip_ch} ch`); x += .6; }
  const start = x;
  for (const m of res) {
    chain(m, m.name.startsWith('sampler') ? 'samp' : 'res');
    if (/conv1$/.test(m.name) && emb.length) {
      line([[x, 0, 0], [x + 2, 0, 0]]); x += 2; ring(x, '+ time');
      emb.forEach(e => {
        put(e, x, -5.4, 'emb', 2.4, .7); line([[x, -4.2, 0], [x, -.6, 0]], EDGE.emb, .9);
        list.at(-1).mesh.userData.tip = () => `time emb: turns the step's number into ${scaleShift ? 'two values per channel, which scale and shift' : 'one value per channel, added at'} every place of the picture: it tells the unit how noisy the picture still is`;
        const src = plate(.7, 2.4, 2.4, FILL.emb, EDGE.emb); src.position.set(x - 4.6, -9.4, 0); src.userData.oid = 'timeemb'; group.add(src); pick.push(src); words.push(src);   // its input, beside the plate's own name
        line([[x - 4.6, -8.2, 0], [x - 4.6, -5.4, 0], [x - .35, -5.4, 0]], EDGE.emb, .9); marks.push({x: x - 4.6, y: -10.8, text: 'denoising step', step: true});
      });
      x += .55;
    }
  }
  if (u.type === 'res' || u.type === 'res+attn') {
    line([[x, 0, 0], [x + 2.2, 0, 0]]); x += 2.2; ring(x, '+ shortcut');
    const a = start + .4, mid = (a + x) / 2, top = 5.4;
    line([[a, 0, 0], [a, top, 0], [x, top, 0], [x, .6, 0]], EDGE.res, .65);
    short.forEach(m => put(m, mid, top, 'res', 2.4, .6));
    if (!short.length) marks.push({x: mid, y: top + .9, text: 'shortcut (unchanged input)'});
    x += .55;
    if (text) head((start + x) / 2, 'resnet', 'resnet');
  }
  if (text) {
    line([[x, 0, 0], [x + 1.2, 0, 0]]); x += 1.2; const from = x;
    transformer();
    line([[x, 0, 0], [x + 2.4, 0, 0]]); x += 2.4; ring(x, '+ attention');
    line([[from, 0, 0], [from, 13.6, 0], [x, 13.6, 0], [x, .6, 0]], EDGE.attn, .65);
    x += .55;
  } else if (qkv.length || out.length) {
    line([[x, 0, 0], [x + 1.2, 0, 0]]); x += 1.2; const from = x;
    attn.forEach(m => chain(m, 'attn'));
    line([[x, 0, 0], [x + 1.4, 0, 0]]); x += 1.4; const fork = x; x += 2.2;
    qkv.forEach((m, j) => { const y = (1 - j) * 3.9; line([[fork, 0, 0], [x, y, 0], [x + .6, y, 0], [x + 2.8, 0, 0]], EDGE.attn, .7); put(m, x + .3, y, 'attn', 2.2, .6); });
    x += 2.8;
    out.forEach(m => chain(m, 'attn'));
    line([[x, 0, 0], [x + 3, 0, 0]]); x += 3; ring(x, '+ attention');
    line([[from, 0, 0], [from, 7.2, 0], [x, 7.2, 0], [x, .6, 0]], EDGE.attn, .65);
    x += .55;
  }
  line([[x, 0, 0], [x + 1, 0, 0]]); x += 1;
  const w = x, shift = -w / 2;
  list.forEach(p => { p.mesh.position.x += shift; p.x += shift; });
  words.concat(group.children.filter(c => c.geometry?.type === 'TorusGeometry')).forEach(c => { c.position.x += shift; });
  marks.forEach(m => { m.x += shift; });
  if (tile) tile.x += shift;
  lines.forEach(l => { group.add(lineOf(l.pts.map(p => p.setX(p.x + shift)), l.color, l.opacity)); });
  scene.add(group);
  return {i, w, group, parts: list, marks, words, tile, text, k: 0};
}

// ---------------------------------------------------------------- the view

export function initUnet(el) {
  let view = null, sig = '';
  store.on('structure', s => {
    const next = s?.kind === 'unet' ? `${s.model?.source}|${s.layers.length}` : '';
    if (next === sig) return;
    sig = next; view?.destroy(); view = null;
    if (next) { try { view = createView(el); } catch (e) { console.error(e); toast(`3D view: ${e.message}`, 'error'); } }
  });
}

function createView(el) {
  const st = store.state, S0 = st.structure, units = S0.layers.map(l => l.unit), n = units.length, meta = S0.unet;
  const S = [].concat(meta.sample_size)[0] || 32;
  const abort = new AbortController(), sig = {signal: abort.signal}, offs = [], on = (ev, fn) => offs.push(store.on(ev, fn));
  const restore = ['btn-resid', 'btn-see'].map(id => { const b = document.getElementById(id); return b && {b, text: b.textContent, title: b.title, pressed: b.getAttribute('aria-pressed'), disabled: b.disabled}; }).filter(Boolean);
  const root = document.createElement('div');
  root.className = 'un-root';
  root.innerHTML = `
    <div class="sc-ctl" role="group" aria-label="UNet view controls">
      <button class="icon" data-act="reset" aria-label="Reset view" title="Reset view (Home)">⌂</button>
      <button data-act="legend" aria-pressed="false" title="What the plates, arcs and pictures mean, and the mouse and keys (?)">Legend</button>
      <button data-act="back" hidden aria-label="Back to the whole U" title="Back (Escape)">← Back</button>
      <span class="sc-read" aria-live="polite"></span>
    </div>
    <div class="un-tint" hidden></div>
    <div class="sc-note" role="status" hidden></div>
    <div class="sc-stage"><canvas aria-hidden="true"></canvas><div class="sc-labels"></div><div class="sc-tip" hidden></div></div>
    <div class="un-bar" role="group" aria-label="Denoising steps"></div>`;
  el.append(root); el.classList.add('unet-on');
  const stage = root.querySelector('.sc-stage'), canvas = stage.querySelector('canvas'), labelsEl = stage.querySelector('.sc-labels'), tip = stage.querySelector('.sc-tip');
  const bar = root.querySelector('.un-bar'), tintEl = root.querySelector('.un-tint'), read = root.querySelector('.sc-read'), backBtn = root.querySelector('[data-act=back]');
  const legend = legendPanel(root, root.querySelector('[data-act=legend]'), KEYS);

  const pick = [];
  const textual = !!S0.model?.text;                                  // a text-guided UNet: a prompt box, its words, attention to them
  const tx = textual ? textRun({root, model: S0.model, signal: abort.signal, changed: () => wordsChanged(), covered: () => !!open || parts?.open === 'text', done: () => refreshState()}) : null;
  if (tx) bar.remove();
  const row = tx ? tx.steps : bar;
  let parts = null;                                                  // the text encoder and the VAE decoder (js/parts.js)
  const kit = stageKit({root, stage, canvas, labelsEl, tip, bar: tx ? {offsetHeight: 1} : bar, signal: abort.signal, buildLabels: () => buildLabels(),
    pickables: () => pick.filter(visibleChain), onFrame: () => tx?.frame(camera, picOut.spr, stage)});
  const {renderer, scene, camera, controls, cell, plate, face, ray, cast, hitPoint, requestRender, flyTo, userCam, label, labelsDirty} = kit;

  // ---------- geometry of the plates
  const side = res => Math.max(3.4, 12 * Math.sqrt(res / S));
  const thick = thickness;
  const lvl = res => Math.log2(S / Math.max(1, res));
  const levels = Math.max(1, ...units.map(u => lvl(u.res)));

  // ---------- the U
  const nodes = [];                                                // [conv_in, ...units, conv_out]: {id, i, x, y, s, t, g, meshes, unit}
  function addNode(o) { o.g = new THREE.Group(); o.meshes = []; scene.add(o.g); nodes.push(o); return o; }
  function addPlate(o, m, dx = 0) { m.position.x = dx; m.userData.node = o; o.g.add(m); o.meshes.push(m); pick.push(m); }
  const io = (id, i, name) => { const o = addNode({id, i, res: S, s: side(S), t: .6, name}); addPlate(o, plate(o.t, o.s, o.s, FILL.io, EDGE.io)); return o; };
  const convIn = io('embed', -1, 'conv_in');
  units.forEach((u, i) => {
    const samp = u.type === 'down' || u.type === 'up';
    const sOut = side(u.res), sIn = samp ? side(u.res_in ?? u.res) : sOut;
    const t = samp ? 1.1 : thick(u.ch_out), att = u.type === 'res+attn' ? .6 : 0;
    const o = addNode({id: `mod:${i}:`, i, unit: u, res: u.res, s: Math.max(sIn, sOut), sIn, sOut, t: t + (att ? att + .14 : 0)});
    if (att) { addPlate(o, plate(t, sIn, sOut, FILL.res, EDGE.res), -(att + .14) / 2); addPlate(o, plate(att, sOut, sOut, FILL.attn, EDGE.attn), (t + .14) / 2); }
    else addPlate(o, plate(t, sIn, sOut, samp ? FILL.samp : FILL.res, samp ? EDGE.samp : EDGE.res));
  });
  const convOut = io('unembed', n, 'conv_out');
  const uNode = i => i < 0 ? convIn : nodes[i + 1];
  { let x = 0, prev = null;
    for (const o of nodes) { if (prev) x += (prev.t + o.t) / 2 + Math.max(3.6, Math.max(prev.s, o.s) * .5) + .6; o.bx = x; prev = o; }
    for (const o of nodes) o.bx -= x / 2; }
  const halfW = nodes.at(-1).bx;

  // where every unit's time input is made: a small block above conv_in (the text encoder is below)
  const timeBox = plate(.7, 3, 3, FILL.emb, EDGE.emb); scene.add(timeBox); pick.push(timeBox);
  timeBox.userData.oid = 'timeemb'; timeBox.userData.tip = () => `Time embedding\n${timeText(S0)}`;
  const timeLabelY = () => timeBox.position.y + 1.5 + Math.max(3.2, 34 * (2 * halfW + 2.4 * PIC) / (stage.clientWidth || 900));

  // pictures: billboards with a frame, always facing the camera, true pixels
  function picture(caption) {
    const c = document.createElement('canvas'); c.width = c.height = 256;
    const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = THREE.NearestFilter;
    const spr = new THREE.Sprite(new THREE.SpriteMaterial({map: tex, toneMapped: false})); spr.scale.set(PIC, PIC, 1); scene.add(spr);
    const p = {spr, c, tex, caption, img: null};
    spr.userData = {pic: p}; pick.push(spr); drawPicture(p, null); return p;
  }
  function drawPicture(p, img) {
    const g = p.c.getContext('2d'); p.img = img;
    g.fillStyle = '#131312'; g.fillRect(0, 0, 256, 256);
    g.imageSmoothingEnabled = false;
    if (img) g.drawImage(img, 4, 4, 248, 248);
    else { g.fillStyle = css('--text-3'); g.font = '22px sans-serif'; g.textAlign = 'center'; g.fillText('no run yet', 128, 136); }
    g.strokeStyle = css('--block-edge'); g.lineWidth = 4; g.strokeRect(2, 2, 252, 252);
    if (img && p.map) {                                              // where the picture looks at the picked word
      g.fillStyle = 'rgba(10, 10, 10, .45)'; g.fillRect(4, 4, 248, 248);
      g.drawImage(heat(p.map.w, p.map.h, p.map.v, t => Math.round(225 * Math.pow(t, 1.2))), 4, 4, 248, 248);
    }
    p.tex.needsUpdate = true; requestRender();
  }
  const picIn = picture('in'), picOut = picture('out');

  // ---------- links: the stream (data flow) and the skip arcs
  const links = new THREE.Group(); scene.add(links);
  const skips = (meta.skips || []).map(k => ({...k, a: uNode(k.from), b: uNode(k.to)}));
  { const byLevel = {};                                             // skips of one level: the inner one lowest and nearest, the outer ones higher and further back
    for (const k of skips) (byLevel[lvl(k.b.unit.res_in ?? k.b.res).toFixed(1)] ??= []).push(k);
    for (const group of Object.values(byLevel)) group.sort((p, q) => (p.b.bx - p.a.bx) - (q.b.bx - q.a.bx)).forEach((k, r) => { k.r = r; k.of = group.length; }); }
  let arcLines = [];
  const portIn = o => open && open.i === o.i ? new THREE.Vector3(o.x - open.w / 2, o.y, 0) : new THREE.Vector3(o.x - o.t / 2, o.y, 0);
  const portOut = o => open && open.i === o.i ? new THREE.Vector3(o.x + open.w / 2, o.y, 0) : new THREE.Vector3(o.x + o.t / 2, o.y, 0);
  function relink() {
    links.traverse(c => { c.geometry?.dispose(); c.material?.dispose(); }); links.clear(); arcLines = [];
    const main = [portOut(convIn)];
    const seg = (a, b) => links.add(lineOf([a, b], '#cfc9bd', .55));
    seg(picIn.spr.position.clone().add(new THREE.Vector3(PIC / 2, 0, 0)), portIn(convIn));
    for (let k = 0; k + 1 < nodes.length; k++) seg(portOut(nodes[k]), portIn(nodes[k + 1]));
    if (open || !parts?.openable('vae')) seg(portOut(convOut), picOut.spr.position.clone().add(new THREE.Vector3(-PIC / 2, 0, 0)));      // else through the VAE decoder's box
    for (const k of skips) {
      const a = k.a, b = k.b, z = (1 - k.r) * Math.min(a.s, b.s) * .34, opened = o => open && open.i === o.i;
      const p0 = opened(a) ? portOut(a) : new THREE.Vector3(a.x + a.t / 2, a.y + (a.sOut ?? a.s) / 2 - .1, z);
      const p3 = opened(b) ? portIn(b) : new THREE.Vector3(b.x - b.t / 2, b.y + (b.sIn ?? b.s) / 2 - .1, z);
      const dx = p3.x - p0.x, lift = 1.2 + k.r * 2.3, c1 = new THREE.Vector3(p0.x + dx * .1, p0.y + lift, z), c2 = new THREE.Vector3(p3.x - dx * .1, p3.y + lift, z);
      const line = lineOf(new THREE.CubicBezierCurve3(p0, c1, c2, p3).getPoints(64), '#8fb9a0', .42);
      line.userData = {skip: k}; links.add(line); arcLines.push(line);
    }
    for (const v of vaes) wireVae(v, seg);
    if (!open) links.add(lineOf([new THREE.Vector3(timeBox.position.x, timeBox.position.y - 1.5, 0), new THREE.Vector3(convIn.x, convIn.y + convIn.s / 2, 0)], EDGE.emb, .7));
    lightArcs();
  }
  function lightArcs() {
    const sel = parseId(st.selection), hot = new Set([hover?.userData.node?.i, sel?.kind === 'mod' ? sel.layer : null].filter(x => x != null));
    const ends = new Set();
    for (const l of arcLines) {
      const k = l.userData.skip, lit = hover === l || hot.has(k.a.i) || hot.has(k.b.i);
      l.material.color.set(lit ? css('--accent') : '#8fb9a0'); if (lit) l.material.color.multiplyScalar(1.6);
      l.material.opacity = lit ? 1 : .42; l.renderOrder = lit ? 2 : 0;
      if (lit) { ends.add(k.a); ends.add(k.b); }
    }
    paintEdges(ends); requestRender();
  }

  // ---------- shown VAEs of this model: the text scene's blue hourglass under the unit it reads (several stack downwards), with one line
  // from that unit and one to the unit it writes. Beside a down/up sampler it steps outward, clear of the slanted stream line.
  let vaes = [];                                                   // {a, i, out, g, meshes}
  function syncVaes() {
    const list = Object.values(st.artifacts || {}).flat().filter(a => a.type === 'vae' && a.meta?.modality === 'unet' && a.model === S0.model?.source && units[a.meta.layer] && store.isShown(a));
    const key = l => l.map(a => a.id).join();
    if (key(list) === key(vaes.map(v => v.a))) return;
    if (hover?.userData.art) { hover = null; tip.hidden = true; }
    for (const v of vaes) { for (const m of v.meshes) pick.splice(pick.indexOf(m), 1); scene.remove(v.g); kit.disposeTree(v.g); }
    vaes = list.map(a => {
      const i = a.meta.layer, out = units[a.meta.out_layer] ? a.meta.out_layer : i, g = new THREE.Group();
      const meshes = VAE_PARTS.map(([dx, w, h]) => {
        const m = plate(w * VK, h * VK, h * VK, VAE_COLOR, '#6d86e0'); m.position.x = dx * VK; m.userData.oid = `art:${a.id}`; m.userData.art = a; g.add(m); pick.push(m); return m;
      });
      scene.add(g); return {a, i, out, g, meshes};
    });
    apply(); labelsDirty(); paintEdges(); updateLegend();
    if (!kit.userMoved && !open) frameHome();
  }
  function placeVaes() {
    const px = (stage.clientWidth || 900) / (2 * halfW + 2.4 * PIC);      // pixels per world unit in the home view: a small stage needs more room for the names
    const done = [];                                                 // a row further down when a neighbour's name would cover this one's
    for (const v of vaes) {
      const o = nodes[v.i + 1], {type, stage} = o.unit, out = type === 'down' || type === 'up' ? (stage === 'down' ? -9 : 9) : 0;
      const drop = o.s / 2 + Math.max(7.5, 28 / px);                       // clear of the unit's name
      const p = v.g.position, step = Math.max(9, 44 / px);
      p.set(o.x + out, o.y - (open?.i === v.i ? Math.max(drop, 11) : drop), 0);        // an opened unit: below its parts
      while (done.some(q => Math.abs(q.x - p.x) < 90 / px && Math.abs(q.y - p.y) < step * .9)) p.y -= step;
      done.push(p);
    }
  }
  function wireVae(v, seg) {
    const p = v.g.position, edge = VAE_PARTS[2][0] * VK, top = VAE_PARTS[2][2] * VK / 2;
    const port = (i, side) => { const o = nodes[i + 1]; return open?.i === i ? (side < 0 ? portIn : portOut)(o) : new THREE.Vector3(o.x + side * o.t / 2, o.y - o.s / 2, 0); };
    const wire = (a, b, color, bend) => links.add(lineOf(bend ? new THREE.QuadraticBezierCurve3(a, a.clone().lerp(b, .5).setY(Math.min(a.y, b.y) - 3), b).getPoints(40) : [a, b], color, .75));
    wire(port(v.i, -1), new THREE.Vector3(p.x - edge, p.y + top, 0), css('--mixed'));
    wire(new THREE.Vector3(p.x + edge, p.y + top, 0), port(v.out, 1), css('--accent'), v.out !== v.i);
  }

  // ---------- layout: level spacing follows the shape of the stage, so the U fills it
  let LY = 12;
  function place() {
    const W = stage.clientWidth || 900, H = stage.clientHeight || 700;
    const ly = Math.max(15, Math.min(H > W ? 60 : 36, ((2 * halfW + 2.4 * PIC) * .85 * H / W - 14) / levels));
    LY = ly;
    for (const o of nodes) o.y = o.unit ? -(lvl(o.unit.res_in ?? o.unit.res) + lvl(o.unit.res)) / 2 * LY : 0;
  }
  function apply() {                                                // node positions, with the opened unit's neighbours slid aside
    const k = open?.k ?? 0, extra = open ? Math.max(0, open.w - nodes[open.i + 1].t) / 2 * k : 0;
    for (const o of nodes) { o.x = o.bx + (open ? Math.sign(o.i - open.i) * extra : 0); o.g.position.set(o.x, o.y, 0); o.g.visible = !(open && o.i === open.i && k > .25); }
    const gap = PIC / 2 + 6;
    picIn.spr.position.set(nodes[0].x - gap, 0, 0); placeOut();
    if (open) { const o = nodes[open.i + 1]; open.group.position.set(o.x, o.y, 0); open.group.scale.set(Math.max(.01, k), 1, 1); }
    timeBox.position.set(convIn.x - 2, convIn.s / 2 + 7, 0); timeBox.visible = !open;
    placeVaes(); relink(); drawParts(); requestRender();
  }

  // ---------- the text encoder and the VAE decoder: closed boxes under the input and on the line to the output picture, unfolding outwards
  const partGroup = new THREE.Group(); scene.add(partGroup);
  let partWires = [];
  const partSpot = name => {
    const y = -PIC / 2 - Math.max(7.5, 36 * (2 * halfW + 2.4 * PIC) / (stage.clientWidth || 900));       // lower on a small stage: room for the picture's name
    if (name === 'text') return {x: picIn.spr.position.x - 1, y, z: 0, s: 5, dir: -1, grow: 'down', rowY: y - 9,          // unfolded: under the picture, ending at conv_in
      to: new THREE.Vector3(convIn.x, convIn.y - convIn.s / 2, 0)};
    const spot = {x: nodes.at(-1).x + 17, y: 0, z: 0, s: 7, dir: 1, grow: 'down', rowX: nodes.at(-1).x + 9, rowY: 0, from: portOut(convOut)};         // on the line to the picture
    if (parts?.open === 'vae') {
      const p = picOut.spr.position, below = parts.exit('vae', spot).below;
      spot.to = p.clone().add(new THREE.Vector3(below ? 0 : -PIC / 2, below ? PIC / 2 : 0, 0));
      spot.extent = [spot.from, ...[-1, 1].flatMap(a => [-1, 1].map(b => p.clone().add(new THREE.Vector3(a * PIC / 2, b * (PIC / 2 + 2.5), 0))))];
      if (tx.beside()) spot.extent.push(p.clone().add(new THREE.Vector3(PIC * 2.6, 0, 0)));       // room for the words
    }
    return spot;
  };
  /** The output picture: after the U, further when the VAE decoder's box is on the line, at the end of its row when that is unfolded. */
  function placeOut() {
    const x = nodes.at(-1).x + PIC / 2 + 6 + (textual ? 32 : 6);
    if (parts?.open !== 'vae') return picOut.spr.position.set(x, 0, 0);
    const e = parts.exit('vae', partSpot('vae'));
    if (e.below) picOut.spr.position.set(e.x, e.y - e.s / 2 - 7 - PIC / 2, 0);
    else picOut.spr.position.set(e.x + e.half + (stage.clientWidth < 600 ? 5 : 13) + PIC / 2, e.y, 0);
  }
  function drawParts() {
    if (!parts) return;
    for (const m of partWires) { const j = pick.indexOf(m); if (j >= 0) pick.splice(j, 1); }
    kit.disposeTree(partGroup); partGroup.clear(); partWires = [];
    if (open) return;                                                // an opened unit has the stage to itself
    parts.build(); parts.mark(st.selection, hover);
    if (parts.ready) read.textContent = parts.open ? '' : homeText();
    const has = n => partWires.some(m => m.userData.part_ === n) && parts.open !== n;
    const wire = (a, b) => partGroup.add(lineOf([a, b], '#cfc9bd', .4)), at = (o, dx, dy) => new THREE.Vector3(o.x + dx, o.y + dy, 0);
    if (has('text')) wire(at(partSpot('text'), 2.5, 0), at(convIn, 0, -convIn.s / 2));
    if (has('vae')) { const p = partSpot('vae'); wire(portOut(convOut), at(p, -p.s / 2, 0)); wire(at(p, p.s / 2, 0), picOut.spr.position.clone().add(new THREE.Vector3(-PIC / 2, 0, 0))); }
  }
  const redrawParts = () => { placeOut(); relink(); drawParts(); labelsDirty(); requestRender(); };
  if (textual) {
    parts = createParts({key: S0.model.source, host: {
      plate({x, y, z, w, h, d, part, oid, cls, off, slab}) {
        const look = partLook(part), m = slab ? plate(slab.t, slab.sIn, slab.sOut, slab.fill, slab.edge) : plate(d, w, h, look.fill, look.edge);
        m.position.set(x, y, z);
        if (slab) m.rotation.y = slab.turn; else { m.rotation.y = Math.PI / 2; m.scale.y = h / w; }     // the closed box: thin towards the camera
        if (cls) { m.material.emissive.set(css(cls === 'mixed' ? '--text-2' : `--${cls}`)); m.material.emissiveIntensity = off ? .08 : .45; }
        Object.assign(m.userData, {oid, cls, part_: part}); partGroup.add(m); pick.push(m); partWires.push(m); return m;
      },
      add: o => partGroup.add(o),
      openUnit(i, l) {                                                // a decoder unit's real parts, as the image VAE view opens a block
        const o = buildParts({i, u: {type: l.type, skip_ch: 0}, layer: {modules: l.modules.map(m => ({name: m.name, params: {weight: m.shape}}))}, plate, scene: partGroup, pick});
        for (const q of o.parts) { Object.assign(q.mesh.userData, {oid: `part:vae:${i}:${q.m.name}`, part_: 'vae'}); partWires.push(q.mesh); }
        return {w: o.w, group: o.group, marks: o.marks, items: o.parts.map(q => ({mesh: q.mesh, name: q.m.name, x: q.x, y: q.y}))};
      },
      label: (pos, text, o) => label(text, () => pos, {cls: o.cls, oid: o.oid, title: o.title, prio: o.fixed ? 10 : o.cls?.startsWith('badge') ? 8 : 6}),
      spot: partSpot, rebuild: redrawParts, render: requestRender,
      frame: pts => { kit.userMoved = true; framePoints(pts, new THREE.Vector3(-.28, .2, 1).normalize(), true); tx.place(); },
      pose: () => ({t: controls.target.clone(), p: camera.position.clone(), moved: kit.userMoved}),
      fly: q => { tx.place(); if (!q.moved) return frameHome(); flyTo(q.t, q.p.distanceTo(q.t), q.p.clone().sub(q.t)); },
      opened: () => { if (open) setOpen(null, false); read.textContent = ''; },
      ran: () => !!state?.has_run, which: () => compare === 'plain' && shown() ? 'plain' : 'x', word: () => wordName(),
    }});
    store.partAnchor = id => { const m = parts.anchor(id); return m ? boxOnScreen([m]) : null; };
  }

  // ---------- opening a unit: its real parts, left to right, with what is added where
  let open = null, openedAt = 0, dead = false, openRaf = 0;
  const encoder = () => !!parts?.openable('text');
  function buildOpen(i) {
    const o = buildParts({i, u: units[i], layer: S0.layers[i], plate, scene, pick, shift: meta.time_scale_shift === 'scale_shift'});
    for (const m of o.words) if (m.userData.oid) m.userData.tip = () => timeText(S0); else Object.assign(m.userData, {oid: 'part:text', tip: () => `prompt words${encoder() ? ' · from the text encoder\nclick to open it' : ''}`});
    return o;
  }
  function dropOpen() {
    if (!open) return;
    for (const m of [...open.parts.map(p => p.mesh), ...open.words]) { const j = pick.indexOf(m); if (j >= 0) pick.splice(j, 1); }
    scene.remove(open.group); kit.disposeTree(open.group); open = null;
  }
  function setOpen(i, frameIt = true) {
    if (i != null) parts?.fold(false);
    cancelAnimationFrame(openRaf);
    if (i != null && open?.i === i) { if (frameIt) frameOpen(); return; }
    const from = open && i != null ? null : open;
    if (i != null) { dropOpen(); open = buildOpen(i); openedAt = performance.now(); addTile(); }
    else if (!from) return;
    const target = i != null ? 1 : 0, t0 = performance.now(), k0 = open.k, ms = reduced.matches ? 0 : MS;
    const step = now => {
      const p = ms ? Math.max(0, Math.min(1, (now - t0) / ms)) : 1;
      open.k = k0 + (target - k0) * (1 - (1 - p) ** 3); apply();
      if (p < 1) openRaf = requestAnimationFrame(step);
      else if (!target) { dropOpen(); apply(); labelsDirty(); paintSee(); tx?.place(); }
    };
    openRaf = requestAnimationFrame(step);
    backBtn.hidden = i == null;
    tx?.place();
    if (i != null) { paintSee(); if (frameIt) setTimeout(() => { if (!dead && open?.i === i) frameOpen(); }, 60); }   // after the inspector window is there
    else if (frameIt) { frameHome(); }
    labelsDirty();
    read.textContent = i == null ? homeText() : `${units[i].label} · ${typeText(units[i])}`;
  }

  // ---------- framing
  const framePoints = (pts, dir, beside = !!open) => kit.framePoints(pts, dir, beside);
  const frameBox = (box, dir, beside) => framePoints(corners(box), dir, beside);
  const homePoints = () => {
    const out = [], add = (x, y, z = 0) => out.push(new THREE.Vector3(x, y, z));
    for (const o of nodes) { add(o.x, o.y + o.s / 2 + 2, o.s / 2); add(o.x, o.y + o.s / 2 + 2, -o.s / 2); add(o.x, o.y - o.s / 2 - 2, o.s / 2); add(o.x, o.y - o.s / 2 - 2, -o.s / 2); }
    for (const v of vaes) { const p = v.g.position; add(p.x - 3, p.y - 5); add(p.x + 3, p.y - 5); }
    add(timeBox.position.x, timeLabelY() + 1);
    for (const p of [picIn, picOut]) { const v = p.spr.position; for (const sx of [-1, 1]) { add(v.x + sx * (PIC / 2 + 3), v.y + PIC / 2); add(v.x + sx * (PIC / 2 + 3), v.y - PIC / 2 - 2); } }
    if (tx && tx.beside()) add(picOut.spr.position.x + PIC * 2.3, 0);          // room for the words
    return out;
  };
  const frameHome = () => { kit.userMoved = false; framePoints(homePoints(), HOME); };
  const frameOpen = () => { const o = nodes[open.i + 1], h = open.w / 2 + 2.5; const t = open.text; frameBox(new THREE.Box3(new THREE.Vector3(o.x - h, o.y - (t ? (tx?.word() != null ? 19 : 13) : 13), -2.5), new THREE.Vector3(o.x + h, o.y + (t ? 16 : 7.5), 2.5)), t ? new THREE.Vector3(-.2, .2, 1).normalize() : OPEN_DIR); };
  const frameNode = o => frameBox(new THREE.Box3(new THREE.Vector3(o.x - 24, o.y - 14, -4), new THREE.Vector3(o.x + 24, o.y + 14, 4)), HOME, true);
  function reset() { parts?.fold(false); if (open) setOpen(null); else frameHome(); }

  // ---------- labels (DOM, projected; a label that would collide with a more important one is left out)
  const typeText = u => ({res: 'resnet block', 'res+attn': 'resnet + attention', down: 'downsampler', up: 'upsampler'})[u.type] || u.type;
  const homeText = () => `${n} units · click one to open it`;
  function buildLabels() {
    drawParts();                                                     // its plates and its labels go together
    const sel = parseId(st.selection), eds = edits();
    for (const o of nodes) {
      const hidden = () => open && open.i === o.i, below = () => hidden() ? null : new THREE.Vector3(o.x, o.y - o.s / 2 - .4, 0);
      const chosen = sel?.kind === 'mod' && sel.layer === o.i;
      label(o.unit ? o.unit.label : o.name, below, {oid: o.id, cls: `un-u${chosen ? ' sel' : ''}${o.unit ? '' : ' norm'}`, prio: chosen ? 9 : eds[o.i] ? 6 : vaes.some(v => v.i === o.i) ? 5 : o.unit?.stage === 'mid' ? 4 : o.unit?.type === 'res' || o.unit?.type === 'res+attn' ? 3 : o.unit ? 2 : 1,
        title: o.unit ? `${o.unit.label} · ${typeText(o.unit)} · ${o.unit.res}×${o.unit.res} · ${o.unit.ch_out} ch` : o.name});
      const es = eds[o.i];
      if (es) {
        const e = es[0], text = es.length > 1 ? `${es.length} edits` : `${e.iv.kind}${e.iv.steps ? ` · steps ${stepsText(e.iv.steps)}` : ''}${e.off ? ' · off' : ''}`;
        label(text, () => hidden() ? null : new THREE.Vector3(o.x, o.y + o.s / 2 + 2.4, 0), {cls: `badge cl-${es.every(x => x.cls === e.cls) ? e.cls : 'mixed'}${es.every(x => x.off) ? ' off' : ''}`, prio: 8, oid: `iv:${e.iv.id}`, keep: true,
          title: es.map(x => `#${x.iv.id} ${x.iv.kind} ${x.iv.site || ''}${x.iv.steps ? ' steps ' + stepsText(x.iv.steps) : ''}`).join('\n')});
      }
    }
    label('Time embedding', () => open ? null : new THREE.Vector3(timeBox.position.x, timeLabelY(), 0), {cls: `ext${st.selection === 'timeemb' ? ' sel' : ''}`, prio: 8, oid: 'timeemb'});
    for (let l = 0; l <= levels; l++) {
      const u = units.find(x => lvl(x.res) === l && x.type !== 'down' && x.type !== 'up'); if (!u) continue;
      const deepest = l === levels;
      label(`${u.res} × ${u.res}`, () => open ? null : new THREE.Vector3((convIn.x + convOut.x) / 2, -l * LY - (deepest ? side(u.res) / 2 + 3.4 : 0), 0), {cls: 'un-lvl', prio: 0});
    }
    const t = uview.timesteps.length ? ` · step ${uview.step}` : '';
    label(`input${t}`, () => picIn.spr.position.clone().add(new THREE.Vector3(0, -PIC / 2 - .7, 0)), {cls: 'un-pic', prio: 5});
    label((shown() === 'plain' ? 'plain, no edits' : shown() === 'diff' ? 'difference ×4' : which === 'x0' ? 'predicted picture' : uview.step + 1 >= uview.n_steps ? 'output picture' : 'after this step') + (picOut.map ? ` · “${picOut.map.word}”` : ''), () => picOut.spr.position.clone().add(new THREE.Vector3(0, -PIC / 2 - .7, 0)), {cls: 'un-pic', prio: 5});
    for (const v of vaes) {
      const oid = `art:${v.a.id}`;
      label(`VAE #${v.a.id}`, () => v.g.position.clone().add(new THREE.Vector3(0, -VAE_PARTS[0][2] * VK / 2, 0)), {cls: `ext ext-vae${st.selection === oid ? ' sel' : ''}`, prio: st.selection === oid ? 9 : 5, oid, title: v.a.name});
    }
    if (open) {
      const o = nodes[open.i + 1], at = (x, y) => () => new THREE.Vector3(o.x + x * open.k, o.y + y, 0);
      label(units[open.i].label, at(0, open.text ? 16 : 9.2), {cls: 'lay', prio: 10, oid: o.id});
      for (const p of open.parts) label(partLabel(p.m.name), at(p.x, p.y - .5), {cls: `child${st.selection === p.mesh.userData.oid ? ' sel' : ''}`, prio: 7, oid: p.mesh.userData.oid, title: p.mesh.userData.tip?.() ?? p.m.name});
      for (const m of open.marks) if (m.words) label(`prompt words${encoder() ? ' · from the text encoder' : ''}`, at(m.x, m.y), encoder() ? {cls: 'wire grp', prio: 8, oid: 'part:text'} : {cls: 'wire', prio: 8});
      else if (m.step) label(uview.timesteps.length ? `${m.text} ${uview.step + 1} · t ${uview.timesteps[uview.step] ?? '?'}` : m.text, at(m.x, m.y), {cls: `wire grp${st.selection === 'timeemb' ? ' sel' : ''}`, prio: 6, oid: 'timeemb'});
      else label(m.text, at(m.x, m.y), m.oid ? {cls: `wire grp${st.selection === m.oid ? ' sel' : ''}`, prio: 8, oid: m.oid} : {cls: 'wire', prio: 2});
      if (open.tileMesh?.visible) label(`where it looks for “${picOut.map?.word ?? wordName()}”`, at(open.tile.x, open.tile.y - 2.3), {cls: 'wire', prio: 6});
    }
  }
  // ---------- Stack edits, selection, block scan, running jobs: how a plate looks
  function edits() {
    const out = {};
    for (const iv of st.stack || []) {
      if (iv.part) continue;                                         // the text encoder's and the VAE's (parts.js)
      const m = /^model\.layers\.(\d+)\./.exec(iv.params?.module || iv.params?.param || '');
      for (const L of m ? [+m[1]] : [].concat(iv.layer ?? [])) if (units[L]) (out[L] ??= []).push({iv, cls: editClass(iv), off: !iv.enabled});
    }
    return out;
  }
  let scan = null, scanGroup = -1, running = null;                   // scan: {units, groups, values}
  const scanValue = i => {
    const r = scan?.units.findIndex(u => u === i || u === units[i]?.label || u?.index === i);
    if (r == null || r < 0) return null;
    const row = scan.values[r]; return scanGroup < 0 ? Math.max(...row) : row[scanGroup];
  };
  const hotColor = t => { const x = Math.max(0, Math.min(1, t)) * (HOT_RAMP.length - 1), i = Math.min(HOT_RAMP.length - 2, x | 0); return new THREE.Color(HOT_RAMP[i]).lerp(new THREE.Color(HOT_RAMP[i + 1]), x - i); };
  let lit = new Set();
  function paintEdges(ends = lit) {
    lit = ends;
    const eds = edits(), sel = parseId(st.selection);
    timeBox.userData.edge.material.color.set(st.selection === 'timeemb' ? css('--accent') : EDGE.emb);
    for (const o of nodes) {
      const es = eds[o.i], cls = es && (es.every(x => x.cls === es[0].cls) ? es[0].cls : 'mixed');
      const chosen = (sel?.kind === 'mod' && sel.layer === o.i) || st.selection === o.id, hov = hover?.userData.node === o;
      for (const m of o.meshes) {
        const u = m.userData, e = u.edge.material, col = chosen || ends.has(o) ? css('--accent') : cls ? css(cls === 'mixed' ? '--text-2' : `--${cls}`) : u.base;
        e.color.set(col); if (chosen || hov || cls || running === o.i || ends.has(o)) e.color.multiplyScalar(running === o.i ? 2.6 : hov ? 1.8 : 1.4);
        const v = scan && o.unit ? scanValue(o.i) : null;
        m.material.color.set(u.fill);
        if (v != null) m.material.color.copy(hotColor(v / scan.max));
        m.material.emissive.set(running === o.i ? u.base : cls ? css(`--${cls === 'mixed' ? 'text-2' : cls}`) : v != null ? m.material.color : '#000000');
        m.material.emissiveIntensity = running === o.i ? .9 : cls ? (es.every(x => x.off) ? .06 : .22) : v != null ? .35 : 0;
      }
    }
    if (open) for (const p of open.parts) {
      const u = p.mesh.userData;
      let chosen = st.selection === u.oid, cls = null, off = false;
      if (open.text) {                                               // a group's name, or a Stack edit on that part
        const es = (eds[open.i] || []).filter(e => SITE_GROUP[e.iv.site] === p.group);
        chosen ||= !!sel?.path && u.oid.startsWith(`${st.selection}.`) || (sel?.kind === 'iv' && es.some(e => e.iv.id === sel.id));
        if (es.length) { cls = es.every(e => e.cls === es[0].cls) ? es[0].cls : 'mixed'; off = es.every(e => e.off); }
        p.mesh.material.emissive.set(cls ? css(`--${cls === 'mixed' ? 'text-2' : cls}`) : '#000000'); p.mesh.material.emissiveIntensity = off ? .08 : .3;
      }
      u.edge.material.color.set(chosen ? css('--accent') : cls ? css(cls === 'mixed' ? '--text-2' : `--${cls}`) : u.base); if (chosen || cls || hover === p.mesh) u.edge.material.color.multiplyScalar(1.7);
    }
    for (const v of vaes) for (const m of v.meshes) {
      const u = m.userData, chosen = st.selection === u.oid;
      u.edge.material.color.set(chosen ? css('--accent') : u.base); if (chosen || hover?.userData.art === v.a) u.edge.material.color.multiplyScalar(1.7);
    }
    parts?.mark(st.selection, hover);
    requestRender();
  }
  function renderTint() {
    tintEl.hidden = !scan; if (!scan) return;
    const groups = scan.groups.map((g, k) => { const list = [].concat(g); return `<option value="${k}"${k === scanGroup ? ' selected' : ''}>steps ${stepsText(list)}</option>`; }).join('');
    tintEl.innerHTML = `<div class="un-th"><b>Block scan</b><button type="button" class="icon" data-t="x" aria-label="Clear the block scan from the plates" title="Clear">×</button></div>
      <div class="faint">how much the final picture changes when a unit is off</div>
      <div class="un-ramp" style="background:linear-gradient(90deg,${HOT_RAMP.join(',')})"></div><div class="un-rr num"><span>0</span><span>${(+scan.max.toPrecision(3))}</span></div>
      <select aria-label="Step group"><option value="-1">largest over all step groups</option>${groups}</select>`;
    tintEl.querySelector('select').onchange = e => { scanGroup = +e.target.value; paintEdges(); };
    tintEl.querySelector('[data-t=x]').onclick = () => { scan = null; renderTint(); paintEdges(); updateLegend(); };
  }
  function setScan(s) {
    if (!s?.values?.length) return;
    scan = {...s, max: Math.max(1e-9, ...s.values.flat())}; scanGroup = -1; renderTint(); paintEdges(); updateLegend();
  }
  window.addEventListener('wb:toolresult', ev => { const r = ev.detail?.res; if (r?.data?.scan) setScan(r.data.scan); if (['denoise', 'step_lens', 'text_to_image', 'dit_step_lens', 'word_maps'].includes(ev.detail?.tool)) { bump++; refreshState(); } }, sig);

  let actTimer = 0;
  function jobsChanged() {
    const busy = (st.jobs || []).some(j => j.status === 'running');
    if (busy && !actTimer) actTimer = setInterval(async () => {
      let a = null; try { a = await api('/api/activity'); } catch { /* next tick */ }
      if (!actTimer || !a) return;
      const L = Number.isInteger(a.layer) ? a.layer : null;
      note(L != null && units[L] ? `running ${units[L].label}${a.n_steps ? ` · step ${a.step + 1} of ${a.n_steps}` : ''}` : '');
      if (L !== running) { running = L; paintEdges(); }
    }, 200);
    if (!busy && actTimer) { clearInterval(actTimer); actTimer = 0; running = null; note(''); paintEdges(); bump++; }
  }
  let legendNote = '';
  const note = t => { if (t !== legendNote) { legendNote = t; updateLegend(); } };

  // ---------- the picked word: its map over the picture, on the units that look at the prompt, and under an opened unit's attn2
  const wordData = new Map(); let wordTok = 0;
  const wordName = () => state?.words?.[tx?.word()] ?? '';
  function addTile() {
    if (!open?.tile) return;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.MeshBasicMaterial({toneMapped: false}));
    m.position.set(open.tile.x, open.tile.y, 0); m.raycast = () => {}; m.visible = false; open.group.add(m); open.tileMesh = m;
  }
  async function wordsChanged() {
    const my = ++wordTok, k = tx.word();
    let d = null;
    if (k != null && state?.has_run && !shown()) {
      const key = `${uview.key}|${uview.step}`;
      if (!wordData.has(key)) {
        if (wordData.size > 32) wordData.clear();
        wordData.set(key, api(`/api/diffusion/words?step=${uview.step}`).catch(e => { wordData.delete(key); toast(e.message, 'error'); return null; }));
      }
      d = await wordData.get(key);
      if (my !== wordTok || dead) return;
    }
    const had = !!picOut.map, map = b64 => ({w: d.w, h: d.h, v: bytes(b64), word: d.words[k]});
    picOut.map = d?.maps[k] ? map(d.maps[k]) : null;
    picOut.units = picOut.map ? d.units.map(u => ({index: u.index, ...map(u.data[k])})) : [];
    drawPicture(picOut, picOut.img); tx.card(picIn.c, picOut.c);
    if (had && !picOut.map) await paintSee(); else paintWords();
    parts?.paintFaces();
    labelsDirty();
  }
  function paintWords() {
    if (open?.tileMesh) open.tileMesh.visible = false;
    for (const u of picOut.units || []) {
      const o = nodes[u.index + 1]; if (!o?.unit) continue;
      const c = heat(u.w, u.h, u.v);
      face(o.meshes[0], o.meshes[0].geometry.parameters.width, Math.min(o.sIn, o.sOut), c);
      if (open?.i === u.index && open.tileMesh) { const m = open.tileMesh; m.material.map?.dispose(); m.material.map = pixelTexture(c); m.material.needsUpdate = true; m.visible = true; }
    }
    requestRender();
  }

  // ---------- see through: blocks -> feature maps -> weights
  let seeMode = 0, seeTok = 0;
  const seeBtn = document.getElementById('btn-see'), residBtn = document.getElementById('btn-resid');
  if (residBtn) { residBtn.disabled = true; residBtn.textContent = 'Residuals: off'; residBtn.setAttribute('aria-pressed', 'false'); residBtn.title = 'Residuals are the text stream between layers; an image UNet has none (use "See through: feature maps")'; }
  const maps = new Map(), weights = new Map();
  const seeLabel = () => { if (seeBtn) { seeBtn.textContent = `See through: ${SEE[seeMode]}`; seeBtn.setAttribute('aria-pressed', String(seeMode > 0)); seeBtn.title = 'See through: blocks → feature maps (RMS over channels at this step) → weights (first convolution)'; } };
  seeBtn?.addEventListener('click', () => { seeMode = (seeMode + 1) % 3; seeLabel(); paintSee(); updateLegend(); }, sig);
  seeLabel();
  function weightImg(name) {
    if (!weights.has(name)) weights.set(name, api(`/api/model/tensor_img?name=${encodeURIComponent(name)}&maxpx=96&mode=mean`).then(d => {
      const v = decode(d.b64, d.h * d.w), mx = d.vscale ?? d.scale ?? d.absmax; return paint(d.w, d.h, i => diverging(v[i], mx));
    }).catch(() => { weights.delete(name); return null; }));
    return weights.get(name);
  }
  async function paintSee() {
    const my = ++seeTok;
    const all = nodes.filter(o => o.unit), hideFaces = () => { for (const m of [...all.flatMap(o => o.meshes), ...(open?.parts.map(p => p.mesh) || [])]) if (m.userData.face) m.userData.face.visible = false; requestRender(); };
    if (!seeMode) { hideFaces(); return paintWords(); }
    if (seeMode === 1) {
      const key = `${uview.key}|${uview.step}|${uview.i}`;
      if (!maps.has(key)) {
        if (maps.size > 64) maps.clear();
        maps.set(key, api(`/api/diffusion/maps?step=${uview.step}&i=${uview.i}`).catch(e => { maps.delete(key); toast(e.message, 'error'); return null; }));
      }
      const d = await maps.get(key);
      if (my !== seeTok || dead || !d) return;
      hideFaces();
      for (const u of d.units) {
        const o = nodes[u.index + 1]; if (!o?.unit) continue;
        const v = bytes(u.data);                                    // one scale per unit: 0 = its lo, 255 = its hi
        face(o.meshes[0], o.meshes[0].geometry.parameters.width, o.sOut === o.sIn ? o.sOut : Math.min(o.sIn, o.sOut), paint(u.w, u.h, i => ramp(v[i] / 255, MAP_RAMP)));
      }
    } else {
      hideFaces();
      for (const o of all) {
        const first = leafs(S0.layers[o.i].modules || []).find(m => m.params?.weight?.length === 4);
        if (!first) continue;
        const c = await weightImg(`model.layers.${o.i}.${first.name}.weight`);
        if (my !== seeTok || dead) return;
        if (c) { face(o.meshes[0], o.meshes[0].geometry.parameters.width, Math.min(o.sIn, o.sOut), c); requestRender(); }
      }
      for (const p of open?.parts || []) {
        if (!p.m.params?.weight) continue;
        const c = await weightImg(`model.layers.${open.i}.${p.m.name}.weight`);
        if (my !== seeTok || dead || !open) return;
        if (c) face(p.mesh, p.mesh.userData.t, p.mesh.userData.s, c);
      }
    }
    paintWords();
  }

  // ---------- the step bar
  let state = null, which = 'x', bump = 0, stateTok = 0, frameTok = 0, frameTimer = 0, playTimer = 0, busyText = '';
  const frames = new Map();
  let compare = 'x';                                                 // text UNets: with edits | plain | diff (the finished picture)
  const comparable = () => !!(state?.plain && state.edits);
  const gone = () => comparable() && !!state.stale;                   // the Stack no longer matches the run: only the plain picture
  const shown = () => comparable() && (compare !== 'x' || gone()) && which === 'x' && uview.step + 1 >= uview.n_steps ? gone() ? 'plain' : compare : null;
  function barHtml() {
    const S1 = uview.n_steps;
    row.hidden = !!tx && !state?.has_run;
    if (!state?.has_run) {
      if (tx) { row.innerHTML = ''; return; }
      bar.innerHTML = `<button type="button" class="primary" data-b="run"${busyText ? ' disabled' : ''}>${esc(busyText || 'Denoise (seed 0, 20 steps)')}</button><span class="faint">${busyText ? '' : 'noise → picture, one model call per step'}</span>`;
      return;
    }
    row.innerHTML = `
      <button type="button" class="icon" data-b="play" aria-label="Play the denoising steps" title="Play / pause (Space)">${playTimer ? '⏸' : '▶'}</button>
      <button type="button" class="icon" data-b="prev" aria-label="Previous step" title="Previous step ([)">‹</button>
      <button type="button" class="icon" data-b="next" aria-label="Next step" title="Next step (])">›</button>
      <input type="range" class="un-slider" min="0" max="${S1 - 1}" value="${uview.step}" aria-label="Denoising step">
      <span class="un-read num" aria-live="polite"></span>
      <span class="ov-seg" role="group" aria-label="What the right picture shows"><button type="button" data-b="x" title="The picture after this step (still noisy until the end)">noisy picture</button><button type="button" data-b="x0" title="The clean picture the model predicts at this step">predicted picture</button></span>
      ${tx && comparable() && !gone() ? '<span class="ov-seg dt-which" role="group" aria-label="Finished picture"><button type="button" data-w="x">with edits</button><button type="button" data-w="plain">plain</button><button type="button" data-w="diff" title="Where the two differ, 4 times stronger">difference</button></span>' : ''}
      ${state.n > 1 ? `<label class="un-img">image <select>${[...Array(state.n).keys()].map(k => `<option value="${k}"${k === uview.i ? ' selected' : ''}>${k + 1}</option>`).join('')}</select></label>` : ''}
      ${state.stale || busyText ? `<span class="un-stale">${esc(busyText || (tx && gone() ? 'the edit this was compared with changed: plain picture' : 'edits or LoRAs changed: run again'))}${busyText ? '' : ' <button type="button" data-b="run">Run again</button>'}</span>` : ''}`;
    row.querySelector('.un-slider').oninput = e => { const k = +e.target.value; stopPlay(); goStep(k); };      // stopPlay rewrites the slider
    const sel = row.querySelector('select'); if (sel) sel.onchange = e => { uview.i = +e.target.value; showStep(); stepEvent(); };
    barRead();
  }
  function barRead() {
    const r = row.querySelector('.un-read'); if (!r) return;
    r.textContent = `step ${uview.step + 1}/${uview.n_steps} · t ${uview.timesteps[uview.step] ?? '?'}`;
    const s = row.querySelector('.un-slider'); if (s) { s.value = uview.step; s.setAttribute('aria-valuetext', r.textContent); }
    row.querySelectorAll('[data-w]').forEach(b => { const onIt = uview.step + 1 >= uview.n_steps && which === 'x' && b.dataset.w === compare; b.classList.toggle('on', onIt); b.setAttribute('aria-pressed', String(onIt)); });
    row.querySelectorAll('.ov-seg [data-b]').forEach(b => { b.classList.toggle('on', b.dataset.b === which); b.setAttribute('aria-pressed', String(b.dataset.b === which)); });
    const p = row.querySelector('[data-b=play]'); if (p) p.textContent = playTimer ? '⏸' : '▶';
  }
  function goStep(k) {
    if (!state?.has_run) return;
    uview.step = Math.max(0, Math.min(uview.n_steps - 1, k)); barRead(); labelsDirty();
    clearTimeout(frameTimer); frameTimer = setTimeout(() => { showStep(); stepEvent(); }, 70);
  }
  const image = url => { if (!frames.has(url)) { if (frames.size > 300) frames.clear(); const im = new Image(); im.src = url; frames.set(url, im.decode().then(() => im, () => { frames.delete(url); return null; })); } return frames.get(url); };
  async function showStep() {
    const my = ++frameTok;
    if (!state?.has_run) { drawPicture(picIn, null); drawPicture(picOut, null); if (seeMode === 1) paintSee(); return; }
    const url = (step, w) => `/api/diffusion/frame?step=${step}&which=${w}&i=${uview.i}&v=${encodeURIComponent(uview.key)}`;
    const how = shown();
    let [a, b, plain] = await Promise.all([image(url(uview.step, 'x')), image(url(which === 'x' ? uview.step + 1 : uview.step, which)), how ? image(url(0, 'plain')) : null]);
    if (my !== frameTok || dead) return;                              // a late answer: the slider has moved on
    if (how && plain && b) b = how === 'plain' ? plain : difference(b, plain);
    picOut.map = null; picOut.units = [];
    drawPicture(picIn, a); drawPicture(picOut, b); tx?.card(picIn.c, picOut.c);
    tx?.caption(uview.step, how === 'plain' ? 'plain, no edits' : how === 'diff' ? 'difference ×4' : which === 'x0' ? 'predicted' : uview.step + 1 >= uview.n_steps ? 'output' : 'after this step');
    if (tx) { await paintSee(); wordsChanged(); } else if (seeMode === 1) paintSee();
  }
  async function refreshState() {
    const my = ++stateTok;
    let s; try { s = await api('/api/diffusion/state'); } catch { return; }
    if (my !== stateTok || dead) return;
    const key = s.has_run ? [s.seed, s.n, s.scheduler, s.n_steps, s.use_stack, s.version, (s.timesteps || []).length, bump, ...(tx ? [s.edits, s.plain] : [])].join('.') : '';
    const made = !!tx && s.version !== state?.version;               // a new run: show its finished picture
    const flipped = !!s.stale !== !!state?.stale;
    const fresh = key !== uview.key, first = !state?.has_run || uview.n_steps !== s.n_steps, changed = JSON.stringify(s) !== JSON.stringify(state);
    state = s;
    if (fresh) {
      frames.clear(); maps.clear();
      Object.assign(uview, {key, n_steps: s.has_run ? s.n_steps : 0, timesteps: s.has_run ? s.timesteps : [], step: first || made ? Math.max(0, (s.n_steps || 1) - 1) : Math.min(uview.step, s.n_steps - 1), i: Math.min(uview.i, (s.n || 1) - 1)});
    }
    if (made) compare = 'x';
    if (tx && (fresh || changed)) { wordData.clear(); const was = tx.beside(); tx.set(s); if (tx.beside() !== was && !open && !kit.userMoved) frameHome(); }
    if (fresh || changed) { barHtml(); labelsDirty(); }
    if (s.has_run) parts?.refresh(key);
    if (fresh || flipped) { showStep(); stepEvent(); }
  }
  async function denoise() {
    if (tx) return tx.submit();
    if (busyText) return;
    const s = state?.has_run ? {seed: state.seed, steps: state.n_steps, n_images: state.n, scheduler: state.scheduler} : {seed: 0, steps: 20};
    busyText = 'denoising…'; barHtml();
    try { await runTool('denoise', s, j => { busyText = `denoising… ${Math.round((j.progress || 0) * 100)}%`; if (!dead) barHtml(); }); }
    catch (e) { toast(e.message, 'error'); }
    busyText = ''; if (!dead) { barHtml(); refreshState(); }
  }
  function stopPlay() { clearTimeout(playTimer); playTimer = 0; barRead(); }
  function togglePlay() {
    if (playTimer) return stopPlay();
    if (!state?.has_run) return;
    if (uview.step >= uview.n_steps - 1) uview.step = -1;
    const tick = () => {
      if (uview.step >= uview.n_steps - 1) return stopPlay();
      uview.step++; barRead(); labelsDirty();
      showStep().then(() => { if (playTimer) playTimer = setTimeout(tick, 260); if (uview.step >= uview.n_steps - 1) { stopPlay(); stepEvent(); } });
    };
    playTimer = setTimeout(tick, 0); barRead();
  }
  row.addEventListener('click', e => {
    const w = e.target.closest('[data-w]')?.dataset.w;
    if (w) { stopPlay(); compare = w; which = 'x'; uview.step = uview.n_steps - 1; barRead(); labelsDirty(); showStep(); stepEvent(); parts?.reload(); return; }
    const a = e.target.closest('[data-b]')?.dataset.b; if (!a) return;
    if (a === 'run') denoise();
    else if (a === 'play') togglePlay();
    else if (a === 'prev' || a === 'next') { stopPlay(); goStep(uview.step + (a === 'next' ? 1 : -1)); }
    else if (a === 'x' || a === 'x0') { which = a; barRead(); labelsDirty(); showStep(); }
  });

  // ---------- picking, mouse, keys
  const visibleChain = o => { for (let x = o; x; x = x.parent) if (!x.visible) return false; return true; };
  const hit = e => { cast(e); return ray.intersectObjects(pick.filter(visibleChain), false)[0]?.object ?? ray.intersectObjects(arcLines, false)[0]?.object ?? null; };
  const oidOf = o => o?.userData.oid ?? o?.userData.node?.id ?? null;
  let down = null, hover = null, tipT = 0, pickedHere = false;
  function choose(oid, point) {                                       // a click on a plate or its label
    const p = parseId(oid);
    if (p?.kind === 'part') {
      if (open) {                                                    // 'prompt words' in an opened unit: back to the U at once, then unfold the encoder
        if (!encoder()) return;
        setOpen(null, false); cancelAnimationFrame(openRaf); dropOpen(); apply(); paintSee(); tx?.place(); frameHome();
      }
      return parts?.click(oid, point);
    }
    if (p?.kind === 'iv') return store.select(oid);
    pickedHere = true; store.select(oid); pickedHere = false;
    if (p?.kind === 'mod' && !p.path) setOpen(p.layer);
    labelsDirty();
  }
  canvas.addEventListener('pointerdown', e => { down = {x: e.clientX, y: e.clientY}; kit.stopFly(); }, {capture: true});
  canvas.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) { if (down) kit.userMoved = true; return; }
    if (e.button || performance.now() - openedAt < 450) return;        // the second press of a double-click: the row has just slid apart
    const o = hit(e), id = oidOf(o);
    if (id) choose(id, ray.intersectObject(o, false)[0]?.point);
    else if (o?.userData.skip) choose(`mod:${o.userData.skip.b.i}:`);
  });
  canvas.addEventListener('pointermove', e => {
    if (e.buttons) { tip.hidden = true; return; }
    const o = hit(e); canvas.style.cursor = o && !o.userData.pic ? 'pointer' : '';
    if (o !== hover) { hover = o; lightArcs(); }
    const u = o?.userData.node?.unit;
    const text = o?.userData.tip ? o.userData.tip(ray.intersectObject(o, false)[0]?.point) : u ? `${u.label} · ${typeText(u)}\n${u.res_in && u.res_in !== u.res ? `${u.res_in}×${u.res_in} → ` : ''}${u.res}×${u.res} · ${u.ch_in} → ${u.ch_out} channels${u.skip_ch ? `\n${u.skip_ch} of the input channels come over the skip` : ''}${scan && scanValue(o.userData.node.i) != null ? `\nblock scan: ${(+scanValue(o.userData.node.i).toPrecision(3))}` : ''}`
      : o?.userData.art ? `VAE #${o.userData.art.id} · ${o.userData.art.name}`
      : o?.userData.part ? o.userData.part.name : o?.userData.skip ? `skip: ${o.userData.skip.a.unit?.label ?? 'conv_in'} → ${o.userData.skip.b.unit.label} · ${o.userData.skip.channels} channels`
      : o?.userData.node ? o.userData.node.name : o?.userData.pic ? (o.userData.pic === picIn ? 'what the model gets at this step' : which === 'x0' ? 'the clean picture the model predicts' : 'the picture after this step') : '';
    tip.hidden = !text; clearTimeout(tipT);
    if (text) { const r = stage.getBoundingClientRect(); tip.style.whiteSpace = 'pre-line'; tip.textContent = text; tip.style.transform = `translate(${Math.min(e.clientX - r.left + 14, r.width - 220)}px, ${e.clientY - r.top + 12}px)`; tipT = setTimeout(() => { tip.hidden = true; }, 6000); }
  });
  canvas.addEventListener('pointerleave', () => { tip.hidden = true; clearTimeout(tipT); if (hover) { hover = null; lightArcs(); } });
  canvas.addEventListener('dblclick', e => {
    if (performance.now() - openedAt < 700) return;
    const o = hit(e), p = hitPoint(e);
    kit.userMoved = true;
    if (o?.userData.part) frameBox(new THREE.Box3().setFromObject(o).expandByScalar(2.5));
    else if (p) flyTo(p, camera.position.distanceTo(controls.target) * (o ? .6 : 1));
  });
  labelsEl.addEventListener('click', e => { const t = e.target.closest('[data-oid]'); if (t) choose(t.dataset.oid); });
  labelsEl.addEventListener('focusin', e => { const t = e.target.closest('[data-oid]'); if (t) labelsEl.querySelectorAll('[tabindex="0"]').forEach(x => { x.tabIndex = -1; }), t.tabIndex = 0; });

  root.querySelector('[data-act=reset]').addEventListener('click', reset);
  backBtn.addEventListener('click', () => setOpen(null));
  function escape(e) {
    if (legend.open) { e.preventDefault(); legend.toggle(false); }
    else if (parts?.escape()) e.preventDefault();
    else if (open) { e.preventDefault(); setOpen(null); }
  }
  root.addEventListener('keydown', e => {
    e.stopPropagation();                                              // the hidden text scene listens on the same parent
    if (e.target.closest('input,select,textarea')) return;
    if (arrowFocus(e, labelsEl)) return;
    else if (e.key === 'Home') { e.preventDefault(); reset(); }
    else if (e.key === 'Escape') escape(e);
    else globalKeys(e);
  });
  function globalKeys(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 'home') { e.preventDefault(); reset(); }
    else if (k === '[' || k === ']') { e.preventDefault(); stopPlay(); goStep(uview.step + (k === ']' ? 1 : -1)); }
    else if (e.code === 'Space' && !e.target.closest?.('button,a,[tabindex]')) { e.preventDefault(); if (!e.repeat) togglePlay(); }
    else if (/^[wasdqe]$/.test(k)) { e.preventDefault(); kit.pan(k); }
  }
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
      [EDGE.attn, 'pink slab', textual ? '= attention: to the picture (attn1), to the prompt (attn2), then a feed-forward; open the unit to see them' : '= the attention that follows it'],
      [EDGE.emb, 'blue plates and lines', textual ? '= the time input (Time embedding block; denoising step in an opened unit), and the prompt\'s words with the k and v of attn2 through which they answer the picture\'s q' : '= the time input (Time embedding block; denoising step in an opened unit)'],
      [EDGE.samp, 'sand wedge', '= down / upsampler: the resolution changes'],
      [EDGE.io, 'grey plate', '= conv_in / conv_out: pixels to channels and back'],
      ['#cfc9bd', 'pale line', '= the data flow, left to right (D = down path, M = middle, U = up path)'],
      ['#8fb9a0', 'green arc', '= skip connection: a down unit\'s output joined into an up unit; hover an end to light it'],
      ['linear-gradient(90deg,#222,#999)', 'pictures', '= left: what the model gets at this step; right: the result'],
      ['var(--steer)', 'coloured edge + badge', '= a Stack edit on that unit (steps shown when limited)'],
    ];
    if (seeMode === 1) rows.push([`linear-gradient(90deg,${MAP_RAMP.map(c => `rgb(${c})`).join(',')})`, 'face picture', '= size (RMS over channels) of the unit\'s output at this step; each unit has its own scale']);
    if (seeMode === 2) rows.push(['linear-gradient(90deg,#ff9646,#101114,#5abeff)', 'face picture', '= weights of the first convolution, out channel × (in × kh × kw); orange negative, blue positive']);
    if (scan) rows.push([`linear-gradient(90deg,${HOT_RAMP.join(',')})`, 'tinted plate', '= block scan: brighter = the picture depends more on it']);
    const prompt = textual ? [{title: 'The prompt', rows: [
      ['#43303a', 'words', '= beside the right picture: hover a word to see where the picture looks at it, click to keep it'],
      [`linear-gradient(90deg,#6a4a24,#f3c46d,#ffecc4)`, 'golden map', '= on the picture, on the units with attn2 and under an opened attn2: where it looks at that word at this step (brighter = more; each has its own scale)'],
      ['#8b867c', 'with edits / plain / difference', '= after a run made with Stack edits: the same run without them, and where the two differ'],
    ]}] : [];
    legend.set([{title: 'The U', rows}, ...prompt, ...(parts?.legend() || []), ...(vaes.length ? [VAE_LEGEND] : [])], legendNote ? [legendNote] : []);
  }

  // ---------- hooks to the rest of the UI
  const prevAnchor = store.anchorOf;
  store.anchorOf = id => {
    const p = parseId(id), part = open?.parts.find(x => x.mesh.userData.oid === id)?.mesh;
    const objs = part ? [part] : id === 'timeemb' ? (open ? open.words.filter(m => m.userData.oid === id) : [timeBox]) : p?.kind === 'art' ? vaes.find(v => v.a.id === p.id)?.meshes ?? [] : p?.kind === 'mod' && units[p.layer] ? (open?.i === p.layer ? [open.group] : nodes[p.layer + 1].meshes) : id === 'embed' ? convIn.meshes : id === 'unembed' ? convOut.meshes : [];
    if (!objs.length) return null;
    return boxOnScreen(objs);
  };
  function boxOnScreen(objs) {
    const b = new THREE.Box3(); objs.forEach(m => b.expandByObject(m));
    const r = canvas.getBoundingClientRect(), xs = [], ys = [];
    for (const x of [b.min.x, b.max.x]) for (const y of [b.min.y, b.max.y]) for (const z of [b.min.z, b.max.z]) { const v = new THREE.Vector3(x, y, z).project(camera); xs.push(r.left + (v.x + 1) / 2 * r.width); ys.push(r.top + (1 - v.y) / 2 * r.height); }
    return new DOMRect(Math.min(...xs), Math.min(...ys), Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  }
  on('selection', async id => {
    const p = parseId(id);
    if (p?.kind === 'run') { try { const r = await api(`/api/runs/${p.id}`); if (!dead && r.result?.data?.scan) setScan(r.result.data.scan); } catch { /* the run window says why */ } }
    else if (p?.kind === 'mod' && units[p.layer] && !pickedHere && open?.i !== p.layer) setOpen(p.layer);
    else if (p?.kind === 'iv' && !pickedHere) { const e = Object.entries(edits()).find(([, list]) => list.some(x => x.iv.id === p.id)); const site = e?.[1].find(x => x.iv.id === p.id).iv.site;
      if (textual && ['cross_out', 'ff_out'].includes(site)) setOpen(+e[0]); else if (e) { if (open) setOpen(null); setTimeout(() => { if (!dead) { kit.userMoved = true; frameNode(nodes[+e[0] + 1]); } }, 60); } }
    labelsDirty(); paintEdges(); lightArcs();
  });
  on('stack', () => { redrawParts(); labelsDirty(); paintEdges(); weights.clear(); if (seeMode === 2) paintSee(); refreshState(); });
  on('jobs', () => { jobsChanged(); refreshState(); });
  on('runs', () => refreshState());
  on('layout', () => requestRender());
  on('shown', syncVaes); on('artifacts', syncVaes);

  kit.watch((w, h, changed) => { if (changed && !open) { place(); apply(); if (!kit.userMoved) { frameHome(); kit.snap(); } } });

  place(); apply(); paintEdges(); updateLegend(); barHtml(); read.textContent = homeText();
  jobsChanged(); refreshState(); syncVaes();
  root.sceneDebug = () => ({open: open?.i ?? null, nodes: nodes.map(o => [o.x, o.y]), see: seeMode, step: uview.step, textures: renderer.info.memory.textures, geometries: renderer.info.memory.geometries});

  return {destroy() {
    dead = true; abort.abort(); offs.forEach(f => f());
    clearInterval(actTimer); actTimer = 0; clearTimeout(playTimer); clearTimeout(frameTimer); clearTimeout(tipT); cancelAnimationFrame(openRaf);
    tx?.destroy(); parts?.destroy(); store.partAnchor = null;
    picIn.tex.dispose(); picOut.tex.dispose(); picIn.spr.material.dispose(); picOut.spr.material.dispose();
    kit.dispose(); frames.clear(); maps.clear(); weights.clear();
    store.anchorOf = prevAnchor;
    for (const r of restore) { r.b.textContent = r.text; r.b.title = r.title; r.b.setAttribute('aria-pressed', r.pressed); r.b.disabled = r.disabled; }
    root.remove(); el.classList.remove('unet-on');
    Object.assign(uview, {step: 0, i: 0, key: '', n_steps: 0, timesteps: []});
  }};
}

// ---------------------------------------------------------------- inspector (mod:<unit>:<path> on a UNet)

const SITE_TEXT = {block_in: 'input of the unit', block_out: 'output of the unit', res_out: 'what the resnet adds', res_neurons: 'channels inside the resnet', attn_out: 'what the attention adds',
  attn_heads: 'attention heads', skip_in: 'the skip part of the input', cross_out: 'what attention to the prompt adds', ff_out: 'what the feed-forward adds'};
export const findIn = (mods, path) => { for (const m of mods || []) { if (m.name === path) return m; const c = findIn(m.children, path); if (c) return c; } return null; };
const leafsOf = mods => (mods || []).flatMap(m => m.children?.length ? leafsOf(m.children) : [m]);

/** What differs between a UNet unit and an image VAE unit (imgvae.js has the other one). */
const UNET_UNIT = {
  stages: {down: 'down path', mid: 'middle', up: 'up path'},
  maps: {event: 'wb:unetstep', wait: 'running one model call…', info: () => `step ${uview.step + 1}${uview.n_steps ? '/' + uview.n_steps : ''} (follows the step bar)`,
    url: (layer, site) => `/api/diffusion/site_out?${new URLSearchParams({layer, site, step: uview.step, k: 24, i: uview.i})}`},
  actions(L, u, add, path = '') {
    const attn = u.sites.includes('attn_out'), text = u.sites.includes('ff_out');
    const maps = site => ({tool: 'feature_maps', inputs: {layer: L, site, step: uview.step}});
    const cross = u.sites.includes('cross_out') ? [add('Stack: scale what the prompt adds', {kind: 'scale', site: 'cross_out', factor: 2}), add('Stack: zero what the prompt adds', {kind: 'zero', site: 'cross_out'})] : [];
    const ff = text ? [add('Stack: scale what the feed-forward adds', {kind: 'scale', site: 'ff_out', factor: 2}), add('Stack: zero what the feed-forward adds', {kind: 'zero', site: 'ff_out'})] : [];
    if (text && /\.attn2\b|\.norm2$/.test(path) && path.startsWith('attn')) return [...pointActions(L, 'cross_out'), maps('cross_out'), ...cross, {tool: 'word_maps', inputs: {blocks: String(L)}}, {tool: 'block_scan'}];
    if (text && /\.(ff|norm3)\b/.test(path)) return [...pointActions(L, 'ff_out'), maps('ff_out'), ...ff, {tool: 'block_scan'}];
    if (text && /\.(attn1|norm1)\b/.test(path)) return [...pointActions(L, 'attn_out'), maps('attn_out'), add('Stack: zero attention heads', {kind: 'ablate_heads', site: 'attn_heads'}), add('Stack: zero what this attention adds', {kind: 'zero', site: 'attn_out'}), {tool: 'block_scan'}];
    return [
      ...pointActions(L, /^attn/.test(path) && attn ? 'attn_out' : /^resnet/.test(path) && u.sites.includes('res_out') ? 'res_out' : 'block_out'),
      maps('block_out'),
      ...(u.sites.includes('res_out') ? [add('Stack: zero what the resnet adds', {kind: 'zero', site: 'res_out'}), {tool: 'stack_bypass', label: 'Stack: skip this unit', inputs: {layers: String(L), part: 'block'}}] : []),
      ...(text && !path ? [...cross, ...ff, {tool: 'word_maps', inputs: {blocks: String(L)}}] : []),
      ...(attn ? [add('Stack: zero attention heads', {kind: 'ablate_heads', site: 'attn_heads'}), {tool: 'stack_bypass', label: 'Stack: skip attention', inputs: {layers: String(L), part: 'attn'}}] : []),
      ...(u.skip_ch ? [add('Stack: zero the skip', {kind: 'zero', site: 'skip_in'})] : []),
      {tool: 'block_scan'},
      {tool: 'train_vae', inputs: {layer: L, in_site: 'block_out', out_site: 'same'}},
    ];
  },
};

const timeLayers = s => s.unet?.time?.find(n => n.name === 'time_embedding')?.children.filter(c => c.params?.weight) ?? [];
/** What the shared time vector is, with the model's own sizes. */
function timeText(s) {
  const [a, b] = timeLayers(s);
  return `the step's noise level t, turned into waves of ${a?.params.weight[1] ?? '?'} values, then by two small layers into one vector of ${b?.params.weight[0] ?? '?'} that every unit shares`;
}
const resnetTime = s => `Each resnet has its own small layer that turns it into ${s.unet?.time_scale_shift === 'scale_shift' ? 'two numbers per channel and scales and shifts with them' : 'one number per channel and adds it'} after the first convolution, the same at every place. Attention gets no time input of its own; it sees it through the stream.`;

/** The window of the 'Time embedding' block. */
export function buildTime(w, ui) {
  const s = store.state.structure, t = timeText(s);
  ui.setTitle(w, 'Time embedding');
  w.body.insertAdjacentHTML('beforeend', `<p>${esc(t[0].toUpperCase() + t.slice(1))}. ${resnetTime(s)}</p>`);
  for (const c of timeLayers(s)) for (const [k, dims] of Object.entries(c.params)) ui.section(w, `Tensor · ${c.name}.${k}`).append(ui.weightView(`${c.name}.${k}`, dims, w));
}

/** ui = the inspector's helpers: {section, setTitle, kv, actions, openAction, weightView} */
export function buildUnit(w, p, ui, kind = UNET_UNIT) {
  const s = store.state.structure, L = p.layer, layer = s.layers[L], u = layer?.unit, path = p.path;
  if (!u) { ui.setTitle(w, 'Unit'); w.body.innerHTML = '<p class="muted">This model has no such unit.</p>'; return; }
  const m = path ? findIn(layer.modules, path) : null;
  ui.setTitle(w, `${u.label}${path ? ` · ${path}` : ''}${m?.type ? ` · ${m.type}` : ''}`);
  const att = /\.transformer_blocks\.\d+\.attn([12])(\.to_[qkv])?$/.exec(path || '')?.[1];
  if (att) w.body.insertAdjacentHTML('beforeend', `<p>${att === '2' ? 'The picture asks (q), the prompt words answer (k, v), and the result is added onto the stream, so attn2 is the only place in the unit where the prompt enters. “Word maps” shows which place looks at which word.'
    : 'The picture\u2019s places look at each other: each asks (q), the others answer (k, v), and the result is added onto the stream.'}</p>`);
  if (/time_emb_proj$/.test(path || '')) {
    w.body.insertAdjacentHTML('beforeend', `<p>The step number becomes one vector shared by all units (“Time embedding”). ${resnetTime(s)}</p>`);
  }
  const facts = ui.section(w, 'Facts');
  if (path && !m) { facts.insertAdjacentHTML('beforeend', `<p class="muted">Module ${esc(path)} is not part of ${esc(u.label)}.</p>`); return; }
  const skip = (s.unet?.skips || []).find(k => k.to === L), feeds = (s.unet?.skips || []).find(k => k.from === L);
  const shape = x => `[${x.join(' × ')}]`;
  facts.insertAdjacentHTML('beforeend', ui.kv([
    ['module', `<code>model.layers.${L}${path ? '.' + esc(path) : ''}</code>`], ['unit', `${esc(u.label)} (index ${L} of ${s.layers.length})`],
    ['stage', esc(kind.stages[u.stage] || u.stage)], ['level', u.level],
    ['resolution', `${u.res_in ?? u.res}×${u.res_in ?? u.res} → ${u.res}×${u.res}`], ['channels', `${u.ch_in} → ${u.ch_out}`],
    ['skip from', u.skip_ch ? `${esc(skip ? unitOf(skip.from)?.label ?? 'conv_in' : '?')} (+${u.skip_ch} channels)` : undefined],
    ['skip goes to', feeds ? esc(unitOf(feeds.to)?.label) : undefined], ['attention heads', u.heads ?? undefined],
    ...Object.entries(m?.params || {}).map(([k, v]) => [k, shape(v)])]));
  const kids = path ? (m.children || []).filter(c => !path.includes('.transformer_blocks.') || c.children?.length || Object.keys(c.params || {}).length) : leafsOf(layer.modules).filter(x => Object.keys(x.params || {}).length);
  if (kids.length) {
    const box = document.createElement('div'); box.className = 'insp-children';
    for (const c of kids) {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'link';
      b.innerHTML = `${esc(c.name.replace(/^(resnet|attn|sampler)\./, '').replace(/^transformer_blocks\.\d+\./, ''))} <span class="faint">${esc(Object.values(c.params || {}).map(shape).join(' '))}</span>`;
      b.onclick = () => store.select(`mod:${L}:${c.name}`); box.append(b);
    }
    ui.section(w, 'Parts').append(box);
  } else if (path) ui.section(w, 'Parts').insertAdjacentHTML('beforeend', '<p class="muted">No parts below this one.</p>');

  // weights: this module's, or (for the whole unit) its first convolution
  if (path?.includes('.transformer_blocks.') && !Object.keys(m.params || {}).length) {
    for (const c of leafsOf([m]).filter(c => c.params?.weight?.length === 2)) ui.section(w, `Weights · ${c.name.slice(path.length + 1)}`).append(ui.weightView(`model.layers.${L}.${c.name}.weight`, c.params.weight, w));
  }
  const own = path ? m : leafsOf(layer.modules).find(x => x.params?.weight?.length === 4);
  for (const [k, dims] of Object.entries(own?.params || {})) {
    if (!path && k !== 'weight') continue;
    const sec = ui.section(w, path ? `Tensor · ${k}` : `Weights · ${own.name}.${k}`);
    if (dims.length === 4) sec.insertAdjacentHTML('beforeend', `<p class="faint">A convolution [${dims.join(' × ')}], shown as out channel (rows) × in·kh·kw (columns).</p>`);
    sec.append(ui.weightView(`model.layers.${L}.${own.name}.${k}`, dims.length === 4 ? [dims[0], dims[1] * dims[2] * dims[3]] : dims, w));
  }
  featurePanel(w, ui, L, u, path, kind.maps);
  const add = (label, inputs) => ({tool: 'stack_add', label, inputs: {layers: String(L), steps: '', ...inputs}});
  ui.actions(w, () => kind.actions(L, u, add, path || ''));
}

function featurePanel(w, ui, L, u, path, src) {
  const sec = ui.section(w, 'Feature maps', 'un-fm');
  const first = u.sites.includes('ff_out') && /\.attn2\b/.test(path) ? 'cross_out' : u.sites.includes('ff_out') && /\.ff\b/.test(path) ? 'ff_out' : /conv2$/.test(path) ? 'res_out' : /^attn/.test(path) && u.sites.includes('attn_out') ? 'attn_out' : /norm2$/.test(path) ? 'res_neurons' : 'block_out';
  sec.insertAdjacentHTML('beforeend', `<div class="un-fmctl"><label>site <select>${u.sites.map(x => `<option value="${x}"${x === first ? ' selected' : ''}>${x}</option>`).join('')}</select></label><span class="faint un-fmstep"></span></div>
    <div class="un-fmbody"><span class="muted">${src.wait}</span></div><div class="un-fmpick" hidden></div><div class="insp-pane"></div>`);
  const sel = sec.querySelector('select'), body = sec.querySelector('.un-fmbody'), pickEl = sec.querySelector('.un-fmpick'), info = sec.querySelector('.un-fmstep'), pane = sec.querySelector('.insp-pane');
  let tok = 0, chosen = null;
  const choose = c => {
    chosen = c; pickEl.hidden = false;
    body.querySelectorAll('[data-c]').forEach(b => b.classList.toggle('on', +b.dataset.c === c));
    pickEl.innerHTML = `<b>channel ${c}</b> <span class="faint">edit it in the Stack:</span> <button type="button" data-k="zero">zero</button> <button type="button" data-k="scale">×2</button>`;
    pickEl.querySelectorAll('[data-k]').forEach(b => { b.onclick = () => ui.openAction(w, pane, {tool: 'stack_add', inputs: {kind: b.dataset.k, layers: String(L), site: sel.value, dims: String(c), factor: 2, steps: ''}}); });
  };
  async function load() {
    const my = ++tok, site = sel.value;
    info.textContent = `${SITE_TEXT[site] || ''} · ${src.info()}`;
    body.classList.add('wait');
    try {
      const d = await api(src.url(L, site));
      if (my !== tok || !sec.isConnected) return;
      const grid = document.createElement('div'); grid.className = 'un-tiles';
      for (const c of d.channels) {
        const v = decodeF32(c.data, d.h * d.w), mx = Math.max(Math.abs(c.lo), Math.abs(c.hi));
        const b = document.createElement('button'); b.type = 'button'; b.dataset.c = c.c; b.title = `channel ${c.c} · RMS ${+c.rms.toPrecision(3)} · ${+c.lo.toPrecision(3)} to ${+c.hi.toPrecision(3)}`;
        b.append(paint(d.w, d.h, i => diverging(v[i], mx)), Object.assign(document.createElement('span'), {textContent: c.c}));
        b.onclick = () => choose(c.c); grid.append(b);
      }
      const mx = Math.max(1e-9, ...d.rms), bars = document.createElement('canvas'); bars.className = 'un-rms'; bars.width = d.rms.length; bars.height = 48;
      const g = bars.getContext('2d'); g.fillStyle = css('--accent'); d.rms.forEach((r, i) => g.fillRect(i, 48 - r / mx * 48, 1, r / mx * 48));
      bars.title = 'RMS of every channel; click one'; bars.onclick = e => { const r = bars.getBoundingClientRect(); choose(Math.max(0, Math.min(d.n_channels - 1, Math.floor((e.clientX - r.left) / r.width * d.n_channels)))); };
      body.replaceChildren(grid);
      body.insertAdjacentHTML('beforeend', `<div class="un-key">${colorKey('−', '+', 'each map has its own scale')}</div><p class="faint">The ${d.channels.length} strongest of ${d.n_channels} channels, ${d.h}×${d.w} true pixels. Below: RMS of all ${d.n_channels}.</p>`);
      body.append(bars);
      if (chosen != null) choose(chosen);
    } catch (e) { if (my === tok) body.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
    body.classList.remove('wait');
  }
  let timer = 0;
  const onStep = () => { if (!sec.isConnected) return window.removeEventListener(src.event, onStep); clearTimeout(timer); timer = setTimeout(load, 120); };
  window.addEventListener(src.event, onStep);
  sel.onchange = () => { chosen = null; pickEl.hidden = true; load(); };
  load();
}
