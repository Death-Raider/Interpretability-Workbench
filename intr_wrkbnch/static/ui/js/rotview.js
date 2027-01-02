// Expanded views of a fitted rotation (the inspector's big mode): the FULL d x d matrix on a canvas with zoom / pan / hover, and the sphere
// view of one rotation plane (three.js mini scene) plus an optional 4D view of two planes. No libraries besides the vendored three.js.
import * as THREE from '../vendor/three.module.js';
import {OrbitControls} from '../vendor/OrbitControls.js';
import {api} from './api.js';

const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
export const COL = {A: '#338ced', M: '#00a888', B: '#e76624', axis: '#c9d1e0', plane: '#d28e05'};

// ------------------------------------------------------------------------------------------------ shared sphere maths
/** Points of A rotated about the w axis by t * theta (t in 0..1) inside the (u, v) plane: [a, b, c] -> [a cos - b sin, a sin + b cos, c]. */
export function latArc(p, theta, n = 24) {
  const out = [];
  for (let i = 0; i <= n; i++) { const t = theta * i / n, c = Math.cos(t), s = Math.sin(t); out.push([p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]]); }
  return out;
}
/** (u, v, w) coordinates -> three.js (x = u, y = w, z = -v): right-handed, the fixed axis points up. */
export const toXYZ = (p, r = 1) => new THREE.Vector3(p[0] * r, p[2] * r, -p[1] * r);

// ------------------------------------------------------------------------------------------------ full matrix
const HALF = (() => {
  const t = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) { const s = i & 0x8000 ? -1 : 1, e = (i >> 10) & 31, f = i & 1023; t[i] = e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15); }
  return t;
})();
const NEG = [59, 111, 182], MID = [138, 143, 152], POS = [231, 102, 36];            // blue - grey - orange, grey at zero
function diverge(t) {                                                              // t in [-1, 1]
  const a = Math.min(1, Math.abs(t)), end = t < 0 ? NEG : POS;
  return [MID[0] + (end[0] - MID[0]) * a, MID[1] + (end[1] - MID[1]) * a, MID[2] + (end[2] - MID[2]) * a];
}

/** Zoomable canvas of the whole matrix. Returns {setLayer(l), destroy()}. */
export function mountMatrix(host, aid, layers) {
  host.innerHTML = `<div class="rv-bar"><label>layer <select class="rv-l">${layers.map(l => `<option>${l}</option>`).join('')}</select></label>
    <label>show <select class="rv-m"><option value="r">R</option><option value="rmi">R − I</option></select></label>
    <label>colour range <select class="rv-r"><option value="auto">auto (99.5 %)</option><option value="max">full (max |value|)</option><option value="1">±1</option><option value="0.1">±0.1</option><option value="0.02">±0.02</option></select></label>
    <button type="button" class="rv-in" title="Zoom in">+</button><button type="button" class="rv-out" title="Zoom out">−</button><button type="button" class="rv-fit" title="Fit the whole matrix (double-click)">fit</button>
    <span class="rv-read faint">hover a cell · wheel: zoom · drag: pan</span></div>
    <div class="rv-wrap"><canvas class="rv-cv" aria-label="Full rotation matrix"></canvas><div class="rv-cb"><canvas width="14" height="256"></canvas><span class="hi"></span><span class="mid">0</span><span class="lo"></span></div></div>`;
  const cv = host.querySelector('.rv-cv'), ctx = cv.getContext('2d'), read = host.querySelector('.rv-read');
  const selL = host.querySelector('.rv-l'), selM = host.querySelector('.rv-m'), selR = host.querySelector('.rv-r');
  let d = 0, R = null, off = null, vmax = 1, scale = 1, ox = 0, oy = 0, hover = null, seq = 0, alive = true;
  const value = (i, j) => R[i * d + j] - (selM.value === 'rmi' && i === j ? 1 : 0);
  const size = () => { const w = Math.max(200, Math.floor(cv.parentElement.clientWidth - 70)); return Math.min(w, Math.floor(innerHeight * .74)); };
  function fit() { const w = parseFloat(cv.style.width) || size(); scale = w / d; ox = oy = 0; }
  function range() {
    const m = selR.value;
    if (m === 'max' || m === 'auto') {
      const a = new Float32Array(d * d);
      for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) a[i * d + j] = Math.abs(value(i, j));
      a.sort(); return m === 'max' ? a[a.length - 1] || 1 : a[Math.floor(a.length * .995)] || a[a.length - 1] || 1;
    }
    return +m;
  }
  function paint() {                                                              // matrix -> 1 pixel per cell, once per (layer, mode, range)
    if (!R) return;
    vmax = range();
    off = off && off.width === d ? off : Object.assign(document.createElement('canvas'), {width: d, height: d});
    const octx = off.getContext('2d'), img = octx.createImageData(d, d);
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) {
      const c = diverge(value(i, j) / vmax), k = (i * d + j) * 4;
      img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    const cb = host.querySelector('.rv-cb canvas').getContext('2d');
    for (let y = 0; y < 256; y++) { const c = diverge(1 - y / 127.5); cb.fillStyle = `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`; cb.fillRect(0, y, 14, 1); }
    const f = x => (Math.abs(x) < 0.01 ? x.toExponential(1) : (+x.toPrecision(2)).toString());
    host.querySelector('.rv-cb .hi').textContent = '+' + f(vmax); host.querySelector('.rv-cb .lo').textContent = '−' + f(vmax);
    draw();
  }
  function draw() {
    if (!off) return;
    const w = size(), dpr = devicePixelRatio || 1;
    if (cv.style.width !== w + 'px') { const first = !cv.style.width; cv.style.width = cv.style.height = w + 'px'; cv.width = cv.height = Math.round(w * dpr); if (first) fit(); }
    scale = Math.max(w / d, Math.min(scale, 60));
    ox = Math.min(0, Math.max(w - d * scale, ox)); oy = Math.min(0, Math.max(w - d * scale, oy));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#10151f'; ctx.fillRect(0, 0, w, w);
    ctx.imageSmoothingEnabled = scale < 1.5; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, ox, oy, d * scale, d * scale);
    if (hover && scale >= 4) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.strokeRect(ox + hover[1] * scale, oy + hover[0] * scale, scale, scale); }
  }
  const cell = e => { const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; return {x, y, i: Math.floor((y - oy) / scale), j: Math.floor((x - ox) / scale)}; };
  cv.addEventListener('mousemove', e => {
    const c = cell(e);
    if (drag) { ox += e.clientX - drag.x; oy += e.clientY - drag.y; drag = {x: e.clientX, y: e.clientY}; draw(); }
    if (c.i >= 0 && c.j >= 0 && c.i < d && c.j < d) { hover = [c.i, c.j]; read.textContent = `row ${c.i} (output dim) · col ${c.j} (input dim) · ${selM.value === 'rmi' ? 'R − I' : 'R'} = ${value(c.i, c.j).toExponential(3)}`; if (!drag) draw(); }
  });
  cv.addEventListener('mouseleave', () => { hover = null; drag = null; draw(); });
  let drag = null;
  cv.addEventListener('mousedown', e => { drag = {x: e.clientX, y: e.clientY}; });
  addEventListener('mouseup', () => { drag = null; });
  const zoomAt = (x, y, k) => { const s = Math.max(1e-3, scale * k), j = (x - ox) / scale, i = (y - oy) / scale; scale = s; ox = x - j * scale; oy = y - i * scale; draw(); };
  cv.addEventListener('wheel', e => { e.preventDefault(); const c = cell(e); zoomAt(c.x, c.y, Math.exp(-e.deltaY * .0015)); }, {passive: false});
  cv.addEventListener('dblclick', () => { fit(); draw(); });
  host.querySelector('.rv-in').onclick = () => zoomAt(size() / 2, size() / 2, 1.6);
  host.querySelector('.rv-out').onclick = () => zoomAt(size() / 2, size() / 2, 1 / 1.6);
  host.querySelector('.rv-fit').onclick = () => { fit(); draw(); };
  selM.onchange = selR.onchange = paint;
  const ro = new ResizeObserver(() => { if (!alive || !host.isConnected) return; if (!host.clientWidth) return; cv.style.width = ''; draw(); }); ro.observe(host);
  async function load(l) {
    const mine = ++seq; read.textContent = 'loading the full matrix…';
    const r = await fetch(`/api/artifacts/${aid}/rotation/${l}/matrix`);
    if (!r.ok) { read.textContent = 'could not load the matrix: ' + r.status; return; }
    const u = new Uint16Array(await r.arrayBuffer());
    if (mine !== seq) return;
    d = Math.round(Math.sqrt(u.length)); R = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) R[i] = HALF[u[i]];
    off = null; cv.style.width = ''; fit(); paint();
    read.textContent = `layer ${l}: ${d} × ${d} = ${(d * d).toLocaleString()} cells · hover a cell · wheel: zoom · drag: pan · double-click: fit`;
  }
  selL.onchange = () => { api; load(+selL.value); host.dispatchEvent(new CustomEvent('rv-layer', {detail: +selL.value, bubbles: true})); };
  return {setLayer(l) { if (+selL.value !== l && layers.includes(l)) selL.value = l; load(l); }, destroy() { alive = false; ro.disconnect(); }};
}

// ------------------------------------------------------------------------------------------------ sphere view
/** Mini three.js scene: one plane's 3D invariant subspace (unit sphere, axis w, great circle, A dot -> arc -> mapped dot, B dot), plus a 4D toggle. */
export function mountSphere(host) {
  host.innerHTML = `<div class="rv-bar"><label>plane <input type="range" class="rv-k" min="0" max="0" value="0"></label><b class="rv-kt"></b>
    <label><input type="checkbox" class="rv-res"> line from mapped to B</label>
    <label><input type="checkbox" class="rv-4d"> 4D view (this plane + the next: double rotation)</label></div>
    <div class="rv-legend"><span><i style="background:${COL.A}"></i>A's state</span><span><i style="background:${COL.M}"></i>s·R·A (the arc is the rotation)</span><span><i style="background:${COL.B}"></i>B's real state</span><span><i style="background:${COL.plane}"></i>angle θ on the plane's great circle</span></div>
    <div class="rv-stage"><canvas></canvas><div class="rv-labs"></div><div class="rv-tip" hidden></div></div><div class="rv-info"></div>`;
  const stage = host.querySelector('.rv-stage'), canvas = stage.querySelector('canvas'), labs = stage.querySelector('.rv-labs'), tip = stage.querySelector('.rv-tip');
  const slider = host.querySelector('.rv-k'), kt = host.querySelector('.rv-kt'), info = host.querySelector('.rv-info');
  const cRes = host.querySelector('.rv-res'), c4 = host.querySelector('.rv-4d');
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true}); renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(40, 1, .1, 100);
  scene.background = new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue('--bg').trim() || '#0b0f17');
  camera.position.set(2.6, 1.7, 3.2);
  const controls = new OrbitControls(camera, canvas); controls.enablePan = false; controls.minDistance = 2; controls.maxDistance = 9;
  let group = new THREE.Group(); scene.add(group);
  let data = null, meta = {}, labels = [], dots = [], need = false, alive = true;
  const render = () => {
    need = false; renderer.render(scene, camera);
    const w = stage.clientWidth, h = stage.clientHeight, v = new THREE.Vector3();
    for (const l of labels) { v.copy(l.p).project(camera); l.n.style.transform = `translate(${((v.x + 1) / 2 * w).toFixed(1)}px,${((1 - v.y) / 2 * h).toFixed(1)}px) translate(-50%,-50%)`; l.n.hidden = v.z > 1; }
  };
  const request = () => { if (!need && alive) { need = true; requestAnimationFrame(render); } };
  controls.addEventListener('change', request);
  const resize = () => { const w = Math.max(240, stage.clientWidth), h = Math.min(Math.round(w * .8), Math.round(innerHeight * .6)); stage.style.height = h + 'px'; renderer.setSize(w, h, false); canvas.style.width = '100%'; canvas.style.height = '100%'; camera.aspect = w / h; camera.updateProjectionMatrix(); request(); };
  const ro = new ResizeObserver(() => { if (host.isConnected && host.clientWidth) resize(); }); ro.observe(host);

  const mkLine = (pts, color, opacity = 1) => new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({color, transparent: opacity < 1, opacity}));
  const lab = (text, p, cls = '') => { const n = el('span', 'rv-lab ' + cls, esc(text)); labs.append(n); labels.push({n, p}); };
  const dot = (p, color, r, tag) => { const m = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 8), new THREE.MeshBasicMaterial({color})); m.position.copy(p); m.userData.tag = tag; group.add(m); dots.push(m); return m; };
  function shell(r4) {
    if (!r4) group.add(new THREE.Mesh(new THREE.SphereGeometry(1, 40, 24), new THREE.MeshBasicMaterial({color: 0x1c2a3e, transparent: true, opacity: .32, depthWrite: false})));
    const ring = (fn, color, op) => { const pts = []; for (let i = 0; i <= 96; i++) pts.push(fn(i / 96 * 2 * Math.PI)); group.add(mkLine(pts, color, op)); };
    if (!r4) for (const lat of [-60, -30, 30, 60]) { const a = lat * Math.PI / 180; ring(t => new THREE.Vector3(Math.cos(a) * Math.cos(t), Math.sin(a), Math.cos(a) * Math.sin(t)), 0x3a4a68, .5); }
    if (!r4) for (let m = 0; m < 4; m++) ring(t => { const p = m * Math.PI / 4; return new THREE.Vector3(Math.cos(t) * Math.cos(p), Math.sin(t), Math.cos(t) * Math.sin(p)); }, 0x3a4a68, .35);
  }
  function build() {
    scene.remove(group); group.traverse(o => { o.geometry?.dispose(); o.material?.dispose?.(); }); group = new THREE.Group(); scene.add(group);
    labs.textContent = ''; labels = []; dots = [];
    if (!data) { request(); return; }
    const k = +slider.value, four = c4.checked && k < data.theta.length - 1, th = data.theta[k], n = data.pts[k].length;
    kt.textContent = `plane ${k + 1} of ${data.theta.length}${k === 0 ? ' · most rotated' : k === data.theta.length - 1 ? ' · least rotated of those kept' : ''} · θ = ${data.deg[k].toFixed(1)}°`;
    if (four) build4D(k); else build3D(k, th, n);
    request();
  }
  function build3D(k, th, n) {
    shell(false);
    group.add(mkLine([new THREE.Vector3(0, -1.35, 0), new THREE.Vector3(0, 1.35, 0)], COL.axis, .9));
    const eq = []; for (let i = 0; i <= 96; i++) { const t = i / 96 * 2 * Math.PI; eq.push(new THREE.Vector3(Math.cos(t), 0, -Math.sin(t))); }
    group.add(mkLine(eq, COL.plane, .9));
    const arcPts = []; for (let i = 0; i <= 48; i++) { const t = th * i / 48; arcPts.push(new THREE.Vector3(1.04 * Math.cos(t), 0, -1.04 * Math.sin(t))); }
    group.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(arcPts), 48, .012, 6), new THREE.MeshBasicMaterial({color: COL.plane})));
    lab('w (fixed axis)', new THREE.Vector3(0, 1.45, 0), 'ax'); lab('u', new THREE.Vector3(1.15, 0, 0), 'ax'); lab('v', new THREE.Vector3(0, 0, -1.15), 'ax');
    lab(`θ = ${data.deg[k].toFixed(1)}°`, arcPts[24].clone().multiplyScalar(1.14), 'th');
    for (let s = 0; s < n; s++) {
      const q = data.pts[k][s], A = q.slice(0, 3), M = q.slice(3, 6), B = q.slice(6, 9);
      group.add(mkLine(latArc(A, th, 28).map(p => toXYZ(p)), COL.M, .55));
      dot(toXYZ(A), COL.A, .028, {s, w: 'A'}); dot(toXYZ(M), COL.M, .028, {s, w: 's·R·A'}); dot(toXYZ(B), COL.B, .028, {s, w: 'B'});
      if (cRes.checked) group.add(mkLine([toXYZ(M), toXYZ(B)], 0x8a8f98, .5));
    }
    const t = ['u', 'v', 'w'].some(a => data.tokens?.[k]?.[a].plus.length) ? data.tokens[k] : null, tk = x => (x || []).map(s => `<code>${esc(JSON.stringify(s))}</code>`).join(' ');
    info.innerHTML = `<p>R rotates this plane by <b>${data.deg[k].toFixed(1)}°</b> and leaves the axis w ${data.w_exact[k] ? 'fixed' : '<i>nearly</i> fixed (no exactly fixed axis exists)'}. A real 3D rotation about w: each A dot moves along its latitude circle by θ to the green dot. The subspace holds ${(100 * data.cover[k][0]).toFixed(1)}% of A's state norm and ${(100 * data.cover[k][1]).toFixed(1)}% of B's; points are normalised onto the sphere. Dots: ${n} held-out ${data.tokens?.[k]?.u.plus.length ? 'token ' : ''}samples. ${data.n_planes} planes in total, ${data.n_fixed} fixed axes${data.n_flipped ? `, ${data.n_flipped} flipped` : ''}.</p>` +
      (t ? `<table class="rx"><tr><th></th><th>+ end tokens</th><th>− end tokens</th></tr>${['u', 'v', 'w'].map(a => `<tr><td>${a}</td><td>${tk(t[a].plus)}</td><td>${tk(t[a].minus)}</td></tr>`).join('')}</table>` : '');
  }
  // 4D: unit S^3 points (u_k, v_k, u_k+1, v_k+1); stereographic projection from (0,0,0,1); far points are compressed so the picture stays in view.
  const stereo = p => { const dn = Math.max(1.02 - p[3], .06), q = new THREE.Vector3(p[0], p[1], p[2]).multiplyScalar(1 / dn), r = q.length(); return r > 1e-9 ? q.multiplyScalar(2.2 * Math.tanh(r / 2.2) / r) : q; };
  function build4D(k) {
    const t1 = data.theta[k], t2 = data.theta[k + 1], P = data.p4[k], n = P.length;
    const ring = (f, color) => { const pts = []; for (let i = 0; i <= 120; i++) pts.push(stereo(f(i / 120 * 2 * Math.PI))); group.add(mkLine(pts, color, .9)); };
    ring(t => [Math.cos(t), Math.sin(t), 0, 0], COL.plane); ring(t => [0, 0, Math.cos(t), Math.sin(t) * .999], 0xa78bfa);
    lab(`plane ${k + 1}: ${data.deg[k].toFixed(1)}°`, stereo([Math.cos(1), Math.sin(1), 0, 0]).multiplyScalar(1.15), 'th'); lab(`plane ${k + 2}: ${data.deg[k + 1].toFixed(1)}°`, new THREE.Vector3(0, 0, 1.8), 'ax');
    const rot = (p, t) => { const a = Math.cos(t * t1), b = Math.sin(t * t1), c = Math.cos(t * t2), d = Math.sin(t * t2); return [p[0] * a - p[1] * b, p[0] * b + p[1] * a, p[2] * c - p[3] * d, p[2] * d + p[3] * c]; };
    for (let s = 0; s < n; s++) {
      const q = P[s], A = q.slice(0, 4), M = q.slice(4, 8), B = q.slice(8, 12), arc = []; for (let i = 0; i <= 40; i++) arc.push(stereo(rot(A, i / 40)));
      group.add(mkLine(arc, COL.M, .55));
      dot(stereo(A), COL.A, .035, {s, w: 'A'}); dot(stereo(M), COL.M, .035, {s, w: 's·R·A'}); dot(stereo(B), COL.B, .035, {s, w: 'B'});
      if (cRes.checked) group.add(mkLine([stereo(M), stereo(B)], 0x8a8f98, .5));
    }
    info.innerHTML = `<p>The 4D subspace spanned by planes ${k + 1} and ${k + 2}: R rotates the first plane by <b>${data.deg[k].toFixed(1)}°</b> and the second by <b>${data.deg[k + 1].toFixed(1)}°</b> at the same time (a double rotation). Unit points on S³ are drawn by stereographic projection from (0,0,0,1); points near the projection pole are compressed. Orange circle = plane ${k + 1}, violet circle = plane ${k + 2} (it becomes a line through the origin). Dots: ${n} held-out samples.</p>`;
  }
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(); ray.params.Points = {threshold: .05};
  canvas.addEventListener('pointermove', e => {
    const r = canvas.getBoundingClientRect(); ndc.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1); ray.setFromCamera(ndc, camera);
    const h = ray.intersectObjects(dots, false).filter(x => x.distance < 99)[0];
    tip.hidden = !h; if (h) { const g = h.object.userData.tag; tip.textContent = `${g.w} · "${(data?.samples?.[g.s] ?? meta.samples?.[g.s] ?? '')}"`; tip.style.transform = `translate(${e.clientX - r.left + 12}px,${e.clientY - r.top + 12}px)`; }
  });
  canvas.addEventListener('pointerleave', () => { tip.hidden = true; });
  slider.oninput = build; cRes.onchange = c4.onchange = build;
  return {
    set(layerData, m) {
      data = layerData; meta = m || {};
      if (data) { data.samples = meta.samples; slider.max = String(data.theta.length - 1); if (+slider.value > data.theta.length - 1) slider.value = '0'; }
      build();
    },
    destroy() { alive = false; ro.disconnect(); renderer.dispose(); },
  };
}
