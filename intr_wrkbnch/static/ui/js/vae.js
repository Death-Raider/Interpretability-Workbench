// A saved VAE on its own, drawn from its two files (docs/PLAN_1.3.md): five plates as an hourglass (three without a hidden layer), one clickable
// fan per weight matrix, its facts. Laid over the 3D stage; the model scene underneath is not touched. Needs no model.
import * as THREE from '../vendor/three.module.js';
import {OrbitControls} from '../vendor/OrbitControls.js';
import {api} from './api.js';
import {store} from './store.js';
import {esc} from './ui.js';
import {decode} from './wview.js';
import {colorKey} from './viewkit.js';
import {VAE_COLOR} from './scene.js';
import {canPad, mountPanel} from './latentpad.js';

const EDGE = '#6d86e0', TALL = 6, STEP = 4.4, THICK = .5;
const NOTE = 'Latents of a VAE are not readable features. To find those, train an SAE.';
const num = v => v == null || !Number.isFinite(+v) ? '–' : `${+(+v).toPrecision(3)}`;
let view = null;

export const closeVae = () => view?.close();

store.on('latentPad', res => openVae(res.data.vae, {result: res}));            // "Open beside the VAE" on a latent_map result

/** pad / result: open with the Latent pad (of that latent_map result) in place of the facts. */
export function openVae(aid, {pad = false, result = null} = {}) {
  closeVae();
  const root = document.createElement('section'), from = document.activeElement, app = document.getElementById('app');
  root.className = 'va-view'; root.setAttribute('role', 'region'); root.setAttribute('aria-label', `VAE ${aid} on its own`);
  root.innerHTML = `<header><b class="va-title">VAE #${+aid}</b><span class="faint">on its own</span><button type="button" class="va-close" title="Close (Esc)">× Close</button></header>
    <div class="va-body"><div class="va-stage"><canvas></canvas><div class="va-labels"></div><div class="sc-tip" hidden></div></div>
    <div class="va-side scroll"><p class="muted">loading…</p></div><div class="va-pad scroll" aria-label="Latent pad"></div></div>`;
  app.append(root); app.classList.add('va-open');            // the windows are hidden meanwhile (css), not closed
  const me = view = {close};
  let scene3d = null;
  store.set('vaeView', aid);                                  // the scene stops animating while covered
  // Esc closes this view; Space and ? must not reach the hidden scene
  const onKey = e => {
    if (document.querySelector('.dialog-back') || e.target.closest?.('input,select,textarea') || (e.key === 'Escape' && e.target.closest?.('.lp-pad[data-moved]'))) return;      // the pad's own Escape goes back to its centre first
    if (e.key === 'Escape') { e.preventDefault(); e.stopImmediatePropagation(); close(); }
    else if (e.key === ' ' || e.key === '?') e.stopPropagation();
  };
  window.addEventListener('keydown', onKey, true);
  const off = store.on('selection', id => { if (id && id !== `art:${aid}`) close(); });      // something else was picked: show it
  function close() {
    if (view !== me) return;
    view = null; off(); window.removeEventListener('keydown', onKey, true);
    scene3d?.dispose(); root.remove(); app.classList.remove('va-open');
    store.set('vaeView', null);
    if (from?.isConnected) from.focus({preventScroll: true});
  }
  const closeBtn = root.querySelector('.va-close'), side = root.querySelector('.va-side');
  closeBtn.onclick = close; closeBtn.focus({preventScroll: true});

  api(`/api/artifacts/${aid}/vae`).then(d => {
    if (view !== me) return;
    root.querySelector('.va-title').textContent = `VAE #${d.id} · ${d.name}`;
    const parts = d.parts.filter(p => p.width > 0), c = {...d.metrics, ...(d.facts?.cfg ?? d.facts)};
    const at = (l, site) => `${String(site).startsWith('vis_') ? 'V' : c.modality === 'unet' ? 'unit ' : 'L'}${l} ${site}`;
    const outSite = !c.out_site || c.out_site === 'same' ? c.in_site : c.out_site, outLayer = c.out_layer >= 0 ? c.out_layer : c.layer;
    const ev = c.heldout_explained_variance ?? c.val_explained_variance;
    const facts = [['model', d.model || c.model], ['point', c.layer == null ? null : `${at(c.layer, c.in_site)} → ${at(outLayer, outSite)}`],
      ['latent size', c.d_lat], ['hidden', c.hidden === 0 ? 'none (linear)' : c.hidden], ['beta', c.beta],
      ['explained variance', ev == null ? null : num(ev)], ['PCA, same size', c.pca_explained_variance == null ? null : num(c.pca_explained_variance)]];
    side.innerHTML = `<h5>Facts</h5><dl class="va-kv">${facts.filter(f => f[1] != null && f[1] !== '').map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')}</dl>
      <p class="muted">${NOTE}</p><h5>Weights</h5><div class="va-chips">${d.weights.map((w, i) => `<button type="button" data-i="${i}" aria-pressed="false">${esc(w.name)}</button>`).join('')}</div>
      <div class="va-detail"><p class="faint">Click a connection to see its matrix.</p></div>`;
    if (canPad(c)) {                                            // steering needs one text-layer point
      const btn = document.createElement('button'), host = root.querySelector('.va-pad');
      btn.type = 'button'; btn.className = 'primary va-padbtn'; btn.textContent = 'Latent pad';
      btn.title = 'A map to steer through: the next word at every spot of a slice through the latent';
      side.prepend(btn);
      const back = () => { root.classList.remove('va-padding'); host.replaceChildren(); scene3d?.latent(null); btn.focus(); };
      btn.onclick = () => {
        root.classList.add('va-padding');
        mountPanel(host, {aid: d.id, result, onBack: back, onMove: v => scene3d?.latent(v)});
        result = null;
      };
      if (pad || result) setTimeout(() => btn.isConnected && btn.onclick());      // once the 3D picture below exists
    }
    const detail = side.querySelector('.va-detail'), chips = [...side.querySelectorAll('.va-chips button')];
    let want = 0;
    const pick = i => {
      const w = d.weights[i], n = ++want;
      chips.forEach((b, j) => b.setAttribute('aria-pressed', String(i === j)));
      scene3d?.select(i);
      detail.innerHTML = `<h5>${esc(w.name)}</h5><p class="faint">reading…</p>`;
      const title = p => parts.find(x => x.key === p)?.label ?? p;
      api(`/api/artifacts/${aid}/vae/tensor?name=${encodeURIComponent(w.name)}&max=512`).then(t => {
        if (n !== want || view !== me) return;
        matrix(detail, w.name, t, title(w.from), title(w.to));
        detail.scrollIntoView({block: 'nearest', behavior: 'smooth'});
      }).catch(e => { if (n === want) detail.innerHTML = `<h5>${esc(w.name)}</h5><p class="err">${esc(e.message)}</p>`; });
    };
    chips.forEach((b, i) => { b.onclick = () => pick(i); });
    try { scene3d = draw(root.querySelector('.va-stage'), parts, d.weights, pick); }
    catch (e) { root.querySelector('.va-labels').innerHTML = `<p class="err">3D view unavailable: ${esc(e.message)}</p>`; }
  }).catch(e => { if (view === me) side.innerHTML = `<p class="err">${esc(e.message)}</p>`; });
}

/** Heatmap (rows = outputs, columns = inputs; same colours as the weight view), histogram, one line of numbers. */
function matrix(host, name, t, from, to) {
  const v = decode(t.data, t.rows * t.cols), top = t.vmax || 1;
  const pooled = t.rows < t.shape[0] || t.cols < t.shape[1];
  host.innerHTML = `<h5>${esc(name)}</h5><p class="va-line num">shape ${t.shape.join(' × ')} · mean ${num(t.mean)} · std ${num(t.std)}</p>
    <canvas class="va-heat" title="rows: ${esc(to)} · columns: ${esc(from)}"></canvas>
    <p class="faint">rows: ${esc(to)} (${t.shape[0]}) · columns: ${esc(from)} (${t.shape[1]})${pooled ? ` · averaged to ${t.rows} × ${t.cols}` : ''}</p>
    <div class="va-key">${colorKey(`−${num(top)}`, `+${num(top)}`)}</div>
    <h5>Values</h5><canvas class="va-hist"></canvas><div class="va-ends num faint"><span>${num(t.hist.edges[0])}</span><span>${num(t.hist.edges.at(-1))}</span></div>`;
  const heat = host.querySelector('.va-heat'), W = host.clientWidth || 300;
  heat.width = t.cols; heat.height = t.rows;
  heat.style.height = `${Math.round(Math.max(90, Math.min(300, W * t.rows / t.cols)))}px`;
  heat.style.imageRendering = t.cols < W ? 'pixelated' : 'auto';
  const g = heat.getContext('2d'), img = g.createImageData(t.cols, t.rows);
  for (let i = 0; i < v.length; i++) {
    const k = Math.sqrt(Math.min(1, Math.abs(v[i]) / top) || 0), [r, gr, b] = v[i] < 0 ? [255, 165, 70] : [90, 215, 255];
    img.data.set([20 + (r - 20) * k, 22 + (gr - 22) * k, 30 + (b - 30) * k, 255], i * 4);
  }
  g.putImageData(img, 0, 0);
  const hist = host.querySelector('.va-hist'), n = t.hist.counts.length, max = Math.max(1, ...t.hist.counts), H = 64, bw = 6;
  hist.width = n * bw; hist.height = H;
  const h = hist.getContext('2d'); h.fillStyle = EDGE;
  t.hist.counts.forEach((c, i) => { const y = c ? Math.max(1, c / max * H) : 0; h.fillRect(i * bw, H - y, bw - 1, y); });
}

/** The 3D picture. -> {select(i), dispose()} */
function draw(stage, parts, weights, pick) {
  const canvas = stage.querySelector('canvas'), labels = stage.querySelector('.va-labels'), tip = stage.querySelector('.sc-tip');
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(32, 1, .5, 500);
  scene.add(new THREE.HemisphereLight(0xf1ece2, 0x0a0a0a, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(-10, 20, 30); scene.add(sun);

  const widest = Math.max(...parts.map(p => p.width));
  const plates = parts.map((p, i) => {           // height follows width on a compressive scale: 1024 and 32 both read
    const h = Math.max(1, TALL * (p.width / widest) ** .4), dz = Math.max(.9, h * .45), x = (i - (parts.length - 1) / 2) * STEP, latent = p.key === 'latent';
    const geo = new THREE.BoxGeometry(THICK, h, dz);
    const mesh = new THREE.Mesh(geo, latent ? new THREE.MeshBasicMaterial({color: EDGE}) : new THREE.MeshStandardMaterial({color: VAE_COLOR, roughness: .7}));
    mesh.position.x = x;
    mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({color: latent ? '#dbe3ff' : EDGE})));
    scene.add(mesh);
    const lab = document.createElement('div');
    lab.className = latent ? 'va-lab latent' : 'va-lab';
    lab.innerHTML = `<span>${esc(p.label)}</span><b class="num">${p.width}</b>`; labels.append(lab);
    return {key: p.key, x, h, dz, lab};
  });

  // one fan per weight matrix: a solid from a band of the sender's face to the same band of the receiver's face; mu above logvar
  const fans = weights.map((w, i) => {
    const a = plates.find(p => p.key === w.from), b = plates.find(p => p.key === w.to);
    if (!a || !b) return null;
    const same = weights.filter(o => o.from === w.from && o.to === w.to), k = same.indexOf(w), gap = same.length > 1 ? .04 : 0;
    const band = p => { const hi = p.h / 2 - p.h * k / same.length - p.h * gap, lo = p.h / 2 - p.h * (k + 1) / same.length + p.h * gap, x = p.x + (p === a ? 1 : -1) * THICK / 2, z = p.dz / 2;
      return [[x, lo, -z], [x, lo, z], [x, hi, z], [x, hi, -z]]; };
    const pts = [...band(a), ...band(b)], geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pts.flat(), 3));
    geo.setIndex([0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2, 1, 2, 6, 1, 6, 5, 0, 4, 7, 0, 7, 3]);
    const color = k ? '#a99be0' : EDGE;
    const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({color, transparent: true, side: THREE.DoubleSide, depthWrite: false}));
    const line = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([0, 4, 1, 5, 2, 6, 3, 7].map(j => new THREE.Vector3(...pts[j]))),
      new THREE.LineBasicMaterial({color, transparent: true}));
    mesh.userData = {i, tip: `${w.name} · ${w.shape.join(' × ')}`};
    scene.add(mesh, line);
    return {mesh, line};
  });

  let raf = 0, hover = null, chosen = null, moved = false;
  const request = () => { raf ||= requestAnimationFrame(render); };
  const controls = new OrbitControls(camera, canvas);
  controls.addEventListener('change', request); controls.addEventListener('start', () => { moved = true; tip.hidden = true; });
  function render() {
    raf = 0;
    fans.forEach((f, i) => { if (!f) return; const on = i === chosen, over = i === hover; f.mesh.material.opacity = on ? .6 : over ? .42 : .17; f.line.material.opacity = on || over ? 1 : .45; });
    renderer.render(scene, camera);
    const W = stage.clientWidth, H = stage.clientHeight, v = new THREE.Vector3();
    const xs = plates.map(p => { v.set(p.x, -p.h / 2, p.dz / 2).project(camera); return {x: (v.x + 1) / 2 * W, y: (1 - v.y) / 2 * H}; });
    const room = Math.min(...xs.slice(1).map((q, i) => Math.abs(q.x - xs[i].x)), 150), base = Math.max(...xs.map(q => q.y));
    plates.forEach((p, i) => Object.assign(p.lab.style, {left: `${xs[i].x}px`, top: `${base + 10}px`, width: `${Math.max(36, room - 3)}px`}));
  }
  /** Back far enough that every plate, and the names below, fit. */
  function frame() {
    const top = TALL / 2, x = (parts.length - 1) / 2 * STEP + 1.2, corners = [];
    for (const p of plates) for (const dx of [-1.2, 1.2]) for (const y of [-top - 1.8, top]) for (const z of [-p.dz / 2, p.dz / 2]) corners.push(new THREE.Vector3(p.x + dx, y, z));
    const dir = new THREE.Vector3(-.38, .24, 1).normalize(), mid = new THREE.Vector3(0, -.7, 0);
    let dist = x * 4;
    for (let n = 0; n < 5; n++) {
      camera.position.copy(mid).addScaledVector(dir, dist); camera.lookAt(mid); camera.updateMatrixWorld();
      dist *= Math.max(...corners.map(c => { const q = c.clone().project(camera); return Math.max(Math.abs(q.x), Math.abs(q.y)); })) / .94;
    }
    camera.position.copy(mid).addScaledVector(dir, dist); controls.target.copy(mid);
    controls.minDistance = dist / 5; controls.maxDistance = dist * 3; controls.update(); request();
  }
  const resize = new ResizeObserver(() => {
    const W = stage.clientWidth, H = stage.clientHeight; if (!W || !H) return;
    renderer.setSize(W, H, false); camera.aspect = W / H; camera.updateProjectionMatrix();
    if (moved) request(); else frame();
  });
  resize.observe(stage);

  const ray = new THREE.Raycaster();
  const under = e => {
    const r = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), camera);
    return ray.intersectObjects(fans.filter(Boolean).map(f => f.mesh), false)[0]?.object.userData ?? null;
  };
  const over = (u, e) => {
    const i = u?.i ?? null;
    if (i !== hover) { hover = i; canvas.style.cursor = u ? 'pointer' : ''; request(); }
    tip.hidden = !u;
    if (u) { const r = stage.getBoundingClientRect(); tip.textContent = u.tip;
      tip.style.transform = `translate(${Math.max(0, Math.min(e.clientX - r.left + 12, r.width - tip.offsetWidth - 4))}px, ${e.clientY - r.top + 14}px)`; }
  };
  let down = null;
  canvas.onpointermove = e => { if (e.pointerType !== 'touch' && !e.buttons) over(under(e), e); };
  canvas.onpointerleave = () => over(null);
  canvas.onpointerdown = e => { down = e.isPrimary && e.button === 0 ? [e.clientX, e.clientY] : null; };
  canvas.onpointerup = e => {                                   // a click or a tap, not the end of a drag
    if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 6) { const u = under(e); if (u) pick(u.i); }
    down = null;
  };
  let tiles = null;                                           // the latent move of the Latent pad: one tile per number, over the latent plate
  function latent(v) {
    if (tiles) tiles.visible = !!v;
    const p = plates.find(q => q.key === 'latent');
    if (v && p) {
      if (tiles?.children.length !== v.length) {
        tiles = new THREE.Group(); scene.add(tiles);
        const cols = Math.max(1, Math.round(Math.sqrt(v.length / 2))), rows = Math.ceil(v.length / cols), size = Math.min(.4, TALL * .9 / rows);
        const geo = new THREE.PlaneGeometry(size * .84, size * .84), z = Math.max(...plates.map(q => q.dz)) / 2 + .3;
        v.forEach((_, i) => {
          const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({depthTest: false, transparent: true}));
          m.position.set(p.x + (i % cols - (cols - 1) / 2) * size, ((rows - 1) / 2 - Math.floor(i / cols)) * size, z); m.renderOrder = 5; tiles.add(m);
        });
      }
      const dim = new THREE.Color('#2a2826'), neg = new THREE.Color('#ffa546'), pos = new THREE.Color('#5ad7ff');
      v.forEach((x, i) => tiles.children[i].material.color.copy(dim).lerp(x < 0 ? neg : pos, Math.sqrt(Math.abs(x))));
    }
    request();
  }
  return {
    latent,
    select(i) { chosen = i; request(); },
    dispose() {
      resize.disconnect(); cancelAnimationFrame(raf); controls.dispose();
      scene.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
      renderer.dispose(); renderer.forceContextLoss();
    },
  };
}
