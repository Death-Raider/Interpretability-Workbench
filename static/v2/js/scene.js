// The scene: the real model as a WebGL world (UI_SPEC.md "Scene", revisions 1 + 2). three.js is vendored locally.
// x = along the layers, y = up, z = toward the viewer. Modules from /api/model/structure stand on the residual
// stream in measured order. Edits colour their layer in place; transcoders/SAEs/graphs sit in a lane in front of
// the model, wired to the exact sites they read/write; a crosscoder over another model/condition brings that model
// in as a ghosted second architecture behind the first. Text + keyboard targets are DOM labels projected each frame.
import * as THREE from '../vendor/three.module.js';
import {OrbitControls} from '../vendor/OrbitControls.js';
import {store, parseId, editClass, OVERLAY_TYPES} from './store.js';
import {pendingItems} from './queue.js';
import {api} from './api.js';
import {toast} from './ui.js';
import {latArc, toXYZ, COL as RCOL} from './rotview.js';

const P = 12;                                                   // layer pitch along x
const STREAM = {y: 0.7, z: 2.2};                                // stream top height, half depth
const DIM = {norm: {w: 0.7, h: 1.5, d: 2.6}, attn: {w: 3.4, h: 3.8, d: 3.4}, mlp: {w: 3.9, h: 4.6, d: 3.4}};
const LANE_Z = 8.5, SLOT_Z = 4, GHOST_Z = -15;
const FOV = 35, MS = 450;
const SPAN = matchMedia('(max-width: 760px)').matches ? 1 : 3;   // layers in view at the start: one fits a phone
const DIR0 = new THREE.Vector3(-0.2, 0.8, 1).normalize();    // default view direction (front, above, a bit left)
const MAIN = new Set(['', 'base', 'current']);
const LORA_KIND = {q: 'q_proj', k: 'k_proj', v: 'v_proj', o: 'o_proj', gate: 'gate_proj', up: 'up_proj', down: 'down_proj'};
const SHOWN_TYPES = ['transcoder', 'clt', 'sae', 'crosscoder', 'graph'];
const BUILDS = {train_transcoder: 'transcoder', train_clt: 'cross-layer transcoder', clt_graph: 'graph', train_sae: 'SAE', train_crosscoder: 'crosscoder', feature_graph: 'graph'};
const OVER_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];   // fixed series order (validated on the dark surface)
const reduced = matchMedia('(prefers-reduced-motion: reduce)');

const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const short = (s, n) => s.length > n ? s.slice(0, n - 1) + '…' : s;
const shape = v => Array.isArray(v) ? `[${v.join('×')}]` : String(v ?? '');
const range = (a, b) => a === b ? `L${a}` : `L${a}–L${b}`;
const condName = c => c.startsWith('model:') && /-Base$/i.test(c) ? `${c.slice(6)} (pretrained)` : c;
const headsOf = iv => { const h = iv.params?.heads ?? iv.params?.head; return h == null ? [] : (Array.isArray(h) ? h : String(h).split(/[,\s]+/)).filter(x => x !== '').map(x => 'H' + x); };
const ease = k => k < .5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;

function ivText(iv) {
  const p = iv.params || {};
  let t;
  if (iv.kind === 'ablate_heads') t = headsOf(iv).length ? `ablate ${headsOf(iv).join(',')}` : 'ablate heads';
  else if ((iv.kind === 'add' || iv.kind === 'set_proj') && p.coef != null && typeof p.direction === 'string') t = `${iv.kind === 'add' ? 'add' : 'set'} ${p.coef}·${p.direction.replace(/^vector:/, 'v')}`;
  else t = iv.label && iv.label !== iv.kind ? `${iv.kind} ${iv.label}` : iv.kind;
  return short(t, 28) + (iv.enabled ? '' : ' · off');
}

/** Where an external artifact reads/writes: [{layer, site, cond, dir}] */
const cltLayers = m => { const l = m.layers; if (Array.isArray(l) && l.length === 2 && l[1] - l[0] > 1) return Array.from({length: l[1] - l[0] + 1}, (_, i) => +l[0] + i);
  return Array.isArray(l) ? l.map(Number) : typeof l === 'string' ? l.split(',').flatMap(part => (([a, b]) => Array.from({length: (b ?? a) - a + 1}, (_, i) => a + i))(part.trim().split('-').map(Number))).filter(Number.isFinite) : []; };   // '4-8', '21,22,23' or '4-6, 8'
function sourcesOf(a) {
  const m = a.meta || {};
  if (a.type === 'crosscoder') return (m.sources || []).map(s => {
    if (Array.isArray(s)) return {layer: +s[0], site: s[1], cond: s.slice(2).join(' ')};
    if (typeof s === 'string') { const [l, site, ...c] = s.trim().split(/\s+/); return {layer: +l, site, cond: c.join(' ')}; }
    return {layer: +s.layer, site: s.site, cond: s.condition ?? s.cond ?? ''};
  }).filter(s => Number.isFinite(s.layer));
  if (a.type === 'graph') return [{layer: +m.src_layer, site: m.src_site || 'resid_post', cond: ''}, {layer: +m.dst_layer, site: m.dst_site || 'resid_post', cond: ''}].filter(s => Number.isFinite(s.layer));
  if (a.type === 'clt') { const ls = cltLayers(m);              // reads every layer's MLP input, writes every layer's MLP output
    return [...ls.map(l => ({layer: l, site: 'mlp_in', cond: '', dir: 'in'})), ...ls.map(l => ({layer: l, site: 'mlp_out', cond: '', dir: 'out'}))]; }
  if (m.layer == null) return [];
  if (a.type === 'transcoder') return [{layer: +m.layer, site: m.in_site || 'mlp_in', cond: '', dir: 'in'}, {layer: +(m.out_layer ?? m.layer), site: m.out_site || 'mlp_out', cond: '', dir: 'out'}];
  return [{layer: +m.layer, site: m.site || 'resid_post', cond: ''}];
}

export function initScene(el) {
  const st = store.state;
  el.classList.add('scene');
  el.innerHTML = `
    <div class="sc-ctl" role="group" aria-label="Scene view controls">
      <button class="icon" data-act="reset" aria-label="Reset view" title="Reset view (Home)">⌂</button>
      <div class="sc-seg" role="group" aria-label="Level of detail">
        <button data-lvl="model" title="All layers (−)">Model</button>
        <button data-lvl="layer" title="A few layers in detail">Layer</button>
        <button data-lvl="component" title="Children of the selected module (+ or double-click)">Component</button>
      </div>
      <button data-act="back" hidden aria-label="Back to layer view" title="Back (Escape)">← Back</button>
      <input type="range" min="0" max="0" value="0" aria-label="First layer in view" title="Slide along the layers">
      <span class="sc-read" aria-live="polite"></span>
    </div>
    <div class="sc-over" hidden></div>
    <div class="sc-legend" hidden></div>
    <div class="sc-hint faint">wheel: slide layers · ctrl+wheel: zoom · drag: orbit · right/middle-drag or WASD/QE: pan · double-click: orbit around that point (on a block: components) · arrows: move focus</div>
    <div class="sc-stage"><canvas aria-hidden="true"></canvas><div class="sc-labels"></div><div class="sc-tip" hidden></div></div>`;
  const stage = el.querySelector('.sc-stage'), canvas = stage.querySelector('canvas'), labelsEl = stage.querySelector('.sc-labels');
  const tip = stage.querySelector('.sc-tip'), legend = el.querySelector('.sc-legend'), overEl = el.querySelector('.sc-over');
  // the legend is one line until clicked (it used to cover the lower third of the scene); the choice is remembered
  let legendOpen = localStorage.getItem('wb.v2.legendOpen') === '1';
  legend.addEventListener('click', () => {
    legendOpen = !legendOpen; localStorage.setItem('wb.v2.legendOpen', legendOpen ? '1' : '0');
    legend.classList.toggle('open', legendOpen); legend.title = legendOpen ? 'Click to collapse' : 'Click to read the whole legend';
  });
  const ctl = el.querySelector('.sc-ctl'), slider = ctl.querySelector('input'), read = ctl.querySelector('.sc-read');
  st.view = {level: 'layer', first: 0, span: SPAN, focus: null, ...st.view, span: st.view.span === 4 ? SPAN : st.view.span};

  // ---------- three.js setup
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(css('--bg'));
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.5, 4000);
  camera.position.copy(DIR0).multiplyScalar(60);
  scene.add(new THREE.HemisphereLight(0xb8cbef, 0x0b0f17, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(-40, 80, 60); scene.add(sun);
  const controls = new OrbitControls(camera, canvas);
  controls.enableZoom = false;                                   // the wheel slides layers; ctrl+wheel zooms (below)
  // fingers have no wheel: let OrbitControls pinch-zoom for touch only (capture = before its own handler reads the flag)
  canvas.addEventListener('pointerdown', e => { controls.enableZoom = e.pointerType === 'touch'; }, {capture: true});
  canvas.addEventListener('wheel', () => { controls.enableZoom = false; }, {capture: true});
  // free camera: right- or middle-drag (or shift+drag) pans in the screen plane, the orbit centre moves with it
  controls.mouseButtons = {LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.PAN};
  controls.screenSpacePanning = true;
  controls.panSpeed = 1.3;
  controls.maxPolarAngle = Math.PI * 0.92;                       // may look from (almost) below too
  let world = new THREE.Group(); scene.add(world);

  const C = {};
  const readColours = () => Object.assign(C, {
    stream: '#1f2b40', norm: '#33415c', attn: '#21406a', mlp: '#2c3a58', io: '#283550', ext: '#1c2a3e', edge: css('--block-edge'),
    accent: css('--accent'), steer: css('--steer'), modified: css('--modified'), ablate: css('--ablate'), mixed: css('--text-2'), text: css('--text'),
  });
  readColours();

  // ---------- render on demand + camera tween
  let need = false, tween = null;
  const requestRender = () => { if (!need) { need = true; requestAnimationFrame(frame); } };
  function frame(now) {
    need = false;
    if (tween) {
      const k = tween.ms ? Math.min(1, (now - tween.t0) / tween.ms) : 1, e = ease(k);
      controls.target.lerpVectors(tween.a.t, tween.b.t, e);
      camera.position.lerpVectors(tween.a.p, tween.b.p, e);
      camera.lookAt(controls.target);
      if (k < 1) requestRender(); else tween = null;
    }
    renderer.render(scene, camera);
    placeLabels();
  }
  function flyTo(target, dist, dir = null) {
    const d = (dir ?? camera.position.clone().sub(controls.target)).normalize();
    tween = {t0: performance.now(), ms: reduced.matches ? 0 : MS, a: {t: controls.target.clone(), p: camera.position.clone()},
             b: {t: target.clone(), p: target.clone().add(d.multiplyScalar(dist))}};
    requestRender();
  }
  controls.addEventListener('change', () => { if (!tween) requestRender(); });
  el.sceneDebug = () => ({cam: camera.position.toArray(), target: controls.target.toArray(), frontZ, ghostZ, view: {...st.view}});   // console aid

  // ---------- view state (shared contract: level/first/span/focus)
  const layers = () => st.structure?.layers || [];
  const nL = () => layers().length;
  const spanOf = () => Math.max(1, Math.min(st.view.span || 3, nL()));
  const clampFirst = f => Math.max(0, Math.min(f, nL() - spanOf()));
  const setView = patch => {
    const v = {...st.view, ...patch};
    if (v.level === 'layer') v.first = clampFirst(v.first);
    if (v.level !== 'component') v.focus = null;
    store.set('view', v);
  };
  const allArts = () => Object.values(st.artifacts || {}).flat();
  const artById = id => allArts().find(a => a.id === id);
  const modOfSel = () => { const p = parseId(st.selection); return p?.kind === 'mod' ? {layer: p.layer, mod: p.path.split('.')[0]} : null; };
  function setLevel(level) {
    const v = st.view;
    if (level === 'component') {
      const f = modOfSel() ?? v.focus;
      if (f && layers()[f.layer]) setView({level, focus: f});
    } else if (level !== v.level) setView({level, first: v.focus ? v.focus.layer - 1 : v.first});
  }
  const zoomLevel = dir => { const o = ['model', 'layer', 'component'], i = o.indexOf(st.view.level) + dir; if (i >= 0 && i < 3) setLevel(o[i]); };

  // ---------- layout (world coordinates)
  const layout = {};                     // layer -> {x0, x1, mods: {name: {x0, x1, kind, dim, ring}}}
  function makeLayout() {
    for (const k of Object.keys(layout)) delete layout[k];
    for (const l of layers()) {
      const mods = l.modules || [], x0 = l.index * P, gaps = mods.map(m => (m.kind === 'attn' || m.kind === 'mlp') ? 1.3 : 0.5);
      const nat = mods.reduce((s, m, i) => s + (DIM[m.kind]?.w ?? 1) + gaps[i], 0), k = (P - 1.4) / nat;
      let x = x0 + 0.9; const out = {};
      mods.forEach((m, i) => {
        const w = (DIM[m.kind]?.w ?? 1) * k;
        out[m.name] = {x0: x, x1: x + w, kind: m.kind, m, dim: DIM[m.kind] ?? DIM.norm, ring: gaps[i] > 1 ? x + w + gaps[i] * k * 0.5 : null};
        x += w + gaps[i] * k;
      });
      layout[l.index] = {x0, x1: x0 + P, mods: out};
    }
  }
  const modOf = (L, kind) => Object.values(layout[L]?.mods || {}).find(m => m.kind === kind);
  /** World point of a site on layer L (column z offset zc). */
  function sitePoint(L, site, zc = 0) {
    const l = layout[L]; if (!l) return null;
    const ring = kind => { const m = modOf(L, kind); return m?.ring != null ? new THREE.Vector3(m.ring, STREAM.y, zc) : null; };
    const top = kind => { const m = modOf(L, kind); return m ? new THREE.Vector3((m.x0 + m.x1) / 2, STREAM.y + m.dim.h, zc) : null; };
    const mlp = modOf(L, 'mlp');
    return ({resid_pre: new THREE.Vector3(l.x0 + 0.4, STREAM.y, zc), resid_post: new THREE.Vector3(l.x1 - 0.4, STREAM.y, zc),
             attn_out: ring('attn'), mlp_out: ring('mlp'), mlp_in: mlp ? new THREE.Vector3(mlp.x0, STREAM.y + 1, zc) : null,
             attn_heads: top('attn'), mlp_neurons: top('mlp')})[site] ?? new THREE.Vector3((l.x0 + l.x1) / 2, STREAM.y, zc);
  }

  // ---------- builders
  let labels = [], pick = [];
  const mat = (color, o = {}) => new THREE.MeshStandardMaterial({color, roughness: .85, metalness: 0, ...o});
  function box(cx, cy, cz, w, h, d, color, {oid, ghost, aria} = {}) {
    const g = new THREE.BoxGeometry(w, h, d);
    const m = new THREE.Mesh(g, mat(color, ghost ? {transparent: true, opacity: .28, depthWrite: false} : {}));
    m.position.set(cx, cy + h / 2, cz);
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({color: C.edge, transparent: !!ghost, opacity: ghost ? .4 : 1}));
    m.add(e); m.userData = {oid, edges: e, aria};
    world.add(m);
    if (oid && !ghost) pick.push(m);
    return m;
  }
  function tube(points, color, r = .07, {opacity = 1, oid} = {}) {
    const curve = points.length === 2 ? new THREE.LineCurve3(...points) : new THREE.CatmullRomCurve3(points);
    const m = new THREE.Mesh(new THREE.TubeGeometry(curve, 32, r, 6), new THREE.MeshBasicMaterial({color, transparent: opacity < 1, opacity}));
    m.userData = {oid}; world.add(m); if (oid) pick.push(m);
    return m;
  }
  const arc = (a, b, lift) => { const mid = a.clone().lerp(b, .5); mid.y = Math.max(a.y, b.y) + lift; return [a, mid, b]; };
  /** DOM label at a world point. kind: 'btn' (focusable object), 'txt'; when(level) decides visibility. */
  function label(p, text, {oid, cls = '', aria, when = () => true, dy = 0, x} = {}) {
    const node = document.createElement(oid ? 'button' : 'span');
    node.className = `sl ${cls}`; node.textContent = text; node.hidden = true;
    if (oid) { node.dataset.oid = oid; node.tabIndex = -1; node.setAttribute('aria-label', aria || text); node.title = aria || text; }
    labelsEl.appendChild(node);
    labels.push({node, p, when, dy, x: x ?? p.x});
    return node;
  }
  function ring(x, zc, ghost) {
    const t = new THREE.Mesh(new THREE.TorusGeometry(.42, .09, 8, 24), new THREE.MeshBasicMaterial({color: C.edge, transparent: !!ghost, opacity: ghost ? .4 : 1}));
    t.rotation.x = Math.PI / 2; t.position.set(x, STREAM.y + .05, zc); world.add(t);
  }

  /** One full architecture (main, or a ghost column for another model/condition). */
  function buildArch(zc, ghost, name) {
    const n = nL(), x0 = -7, x1 = n * P + 8;
    box((x0 + x1) / 2, 0, zc, x1 - x0, STREAM.y, STREAM.z * 2, C.stream, {ghost});
    const s = st.structure;
    box(-4, STREAM.y, zc, 3.6, 2.4, 5, C.io, {oid: ghost ? null : 'embed', ghost, aria: `embed_tokens ${shape(s.embed?.params?.weight)}`});
    box(n * P + 1, STREAM.y, zc, .7, 1.5, 2.6, C.norm, {oid: ghost ? null : 'final_norm', ghost, aria: 'final norm'});
    box(n * P + 4.5, STREAM.y, zc, 3.6, 2.4, 5, C.io, {oid: ghost ? null : 'unembed', ghost, aria: `lm_head ${shape(s.unembed?.params?.weight)}`});
    if (ghost) {
      label(new THREE.Vector3(-6, STREAM.y + 3.5, zc), name, {cls: 'ghost-lbl'});
      for (const l of layers()) for (const m of Object.values(layout[l.index].mods)) {
        box((m.x0 + m.x1) / 2, STREAM.y, zc, m.x1 - m.x0, m.dim.h, m.dim.d, C[m.kind] || C.norm, {ghost: true});
        if (m.ring != null) ring(m.ring, zc, true);
      }
      return;
    }
    const lv = () => st.view.level !== 'model';
    label(new THREE.Vector3(-4, STREAM.y + 2.4, 0), 'embed_tokens', {oid: 'embed', aria: `embed_tokens ${shape(s.embed?.params?.weight)}`, cls: 'mod', when: lv});
    label(new THREE.Vector3(n * P + 4.5, STREAM.y + 2.4, 0), s.tied_embeddings ? 'lm_head · tied' : 'lm_head', {oid: 'unembed', aria: `lm_head ${shape(s.unembed?.params?.weight)}${s.tied_embeddings ? ', tied with embed_tokens' : ''}`, cls: 'mod', when: lv});
    const every = Math.ceil(n / 10);
    for (const l of layers()) {
      const L = l.index, lay = layout[L];
      label(new THREE.Vector3((lay.x0 + lay.x1) / 2, 0, STREAM.z + 1.4), `L${L}`, {oid: `resid:${L}`, aria: `L${L} residual stream (${l.modules.map(m => m.name).join(', ')})${edits[L] ? (edits[L].cls === 'mixed' ? ', mixed edits' : ', edited') : ''}`, cls: `lay${edits[L] ? ` cl-${edits[L].cls}${edits[L].off ? ' off' : ''}` : ''}`,
        when: lvl => lvl !== 'model' || L % every === 0 || edits[L]});
      for (const m of Object.values(lay.mods)) {
        const oid = `mod:${L}:${m.m.name}`, aria = `L${L} ${m.m.name} ${m.m.type}`;
        box((m.x0 + m.x1) / 2, STREAM.y, 0, m.x1 - m.x0, m.dim.h, m.dim.d, C[m.kind] || C.norm, {oid, aria});
        if (m.ring != null) ring(m.ring, 0);
        if (m.ring != null) tube(arc(new THREE.Vector3(m.x1, STREAM.y + m.dim.h * .6, 0), new THREE.Vector3(m.ring, STREAM.y + .1, 0), .3), C.edge, .05);
        label(new THREE.Vector3((m.x0 + m.x1) / 2, STREAM.y + m.dim.h, 0), m.kind === 'norm' ? m.m.name.replace('post_attention_layernorm', 'post-attn norm').replace('input_layernorm', 'input norm') : m.m.name,
          {oid, aria, cls: m.kind === 'norm' ? 'mod norm' : 'mod', when: lvl => lvl === 'component' || lvl === 'layer' && spanOf() <= (m.kind === 'norm' ? 3 : 4)});
      }
    }
  }

  // ---------- in-place edits (stack + active LoRAs): per layer badges, tray colour, component colour
  let edits = {};
  // 'router:2; experts:2/0,2' (the train_moe grammar) -> [{L, router, experts: [..] | null}]
  function moeTargets(spec) {
    const out = [], moeL = Object.keys(layout).map(Number).filter(L => layers()[L].modules.some(m => m.moe));
    const nums = (s, all) => !s || s === 'all' ? all : s.split(',').flatMap(p => { const [a, b = a] = p.split('-').map(Number); return Number.isFinite(a) ? all.filter(x => x >= a && x <= b) : []; });
    for (const item of String(spec || '').replace(/ /g, '').split(/[;\n]+/)) {
      const m = /^(router|experts?):([^/]*)(?:\/(.*))?$/.exec(item); if (!m) continue;
      for (const L of nums(m[2], moeL)) {
        const E = layers()[L].modules.find(x => x.moe).moe.num_experts;
        out.push({L, router: m[1] === 'router', experts: m[1] === 'router' ? null : nums(m[3], [...Array(E).keys()])});
      }
    }
    return out;
  }
  const runInputs = {};                    // run id -> inputs of a training started with Run (not through the queue)
  function pendingTrainings() {
    const specs = pendingItems().filter(i => i.tool === 'train_moe').map(i => ({spec: i.inputs.targets, state: i.state === 'running' ? 'training' : 'queued'}));
    for (const j of st.jobs || []) {
      if (j.tool !== 'train_moe' || j.status !== 'running') continue;
      if (runInputs[j.run_id] === undefined) { runInputs[j.run_id] = null; api(`/api/runs/${j.run_id}`).then(r => { runInputs[j.run_id] = r.inputs || null; rebuild(); }).catch(() => {}); }
      if (runInputs[j.run_id]) specs.push({spec: runInputs[j.run_id].targets, state: 'training'});
    }
    return specs;
  }

  function collectEdits() {
    edits = {};
    const at = L => edits[L] ??= {badges: [], hl: {}, heads: [], router: null, experts: new Map()};
    const hl = (L, key, cls, off) => (at(L).hl[key] ??= []).push({cls, off});
    // mark one MoE block's router / experts (and its box in the layer view)
    const moeMark = (L, router, experts, cls, off) => {
      const blk = layers()[L]?.modules.find(m => m.moe); if (!blk) return;
      hl(L, blk.kind, cls, off);
      if (router) { at(L).router = {cls, off}; hl(L, `${blk.name}.${blk.moe.router}`, cls, off); }
      if (experts?.length) { hl(L, `${blk.name}.${blk.moe.experts}`, cls, off); for (const e of experts) if (!at(L).experts.get(e) || !off) at(L).experts.set(e, {cls, off}); }
    };
    const patched = (targets, cls, off, badge) => {
      const seen = new Set();
      for (const t of moeTargets(targets)) {
        if (!layout[t.L]) continue;
        moeMark(t.L, t.router, t.experts, cls, off);
        if (!seen.has(t.L)) { seen.add(t.L); at(t.L).badges.push({...badge, cls, off}); }
      }
    };
    for (const iv of st.stack) {
      if (iv.kind === 'moe_patch') { patched(artById(iv.params?.artifact)?.meta?.targets, editClass(iv), !iv.enabled, {text: ivText(iv), oid: `iv:${iv.id}`}); continue; }
      const wm = (iv.kind === 'weight_edit' || iv.kind === 'weight_mask') && /\.(\d+)\.(.+)$/.exec(iv.params?.module || '');
      if (wm) {                                // a weight change lights only the module that holds the weights
        const L = +wm[1], rel = wm[2], cls = editClass(iv), off = !iv.enabled;
        if (!layout[L]) continue;
        const blk = layers()[L].modules.find(m => rel === m.name || rel.startsWith(`${m.name}.`));
        at(L).badges.push({text: ivText(iv), cls, off, oid: `iv:${iv.id}`});
        if (blk?.moe && rel === `${blk.name}.${blk.moe.router}`) moeMark(L, true, null, cls, off);
        else if (blk?.moe && rel.startsWith(`${blk.name}.${blk.moe.experts}.`)) moeMark(L, false, [parseInt(rel.slice(`${blk.name}.${blk.moe.experts}.`.length), 10)], cls, off);
        else { if (blk) hl(L, blk.kind, cls, off); hl(L, rel, cls, off); }
        continue;
      }
      for (const L of [].concat(iv.layer)) {
      if (!layout[L]) continue;
      const cls = editClass(iv), off = !iv.enabled, site = iv.site || 'resid_post';
      at(L).badges.push({text: ivText(iv), cls, off, oid: `iv:${iv.id}`});
      hl(L, /^attn/.test(site) ? 'attn' : /^mlp/.test(site) ? 'mlp' : 'resid', cls, off);
      if (iv.kind === 'ablate_heads') at(L).heads.push(...headsOf(iv));
      else if (iv.site === 'attn_heads' && iv.params?.dims?.length && st.structure?.head_dim) at(L).heads.push(`H${Math.floor(iv.params.dims[0] / st.structure.head_dim)}`);
      }
    }
    for (const p of pendingTrainings()) patched(p.spec, 'modified', true, {text: `${p.state}: ${p.spec}`.slice(0, 48), oid: undefined});
    for (const lo of st.activeLoras || []) {
      const a = artById(typeof lo === 'object' ? lo.id : lo); if (!a) continue;
      const m = a.meta || {}, want = (m.modules?.length ? m.modules : (m.kinds || []).map(k => LORA_KIND[k] || k)).map(String);
      for (const L of m.layers || []) {
        if (!layout[L]) continue;
        at(L).badges.push({text: `LoRA #${a.id}`, cls: 'modified', off: false, oid: `art:${a.id}`});
        for (const mod of layers()[L].modules) for (const c of [mod, ...(mod.children || [])])
          if (want.some(w => c.name === w || c.name.split('.').pop() === w)) { hl(L, mod.kind, 'modified', false); hl(L, c.name, 'modified', false); }
      }
    }
  }
  function settleEdits() {             // one colour per layer: the edit kind, or neutral 'mixed' when kinds differ
    for (const e of Object.values(edits)) {
      const kinds = new Set(e.badges.filter(b => !b.off).map(b => b.cls));
      e.cls = kinds.size > 1 ? 'mixed' : (e.badges.find(b => !b.off) ?? e.badges[0]).cls; e.off = !kinds.size;
    }
  }
  const markBox = (b, h) => {           // outline = touched; glow = applied now (queued / switched-off edits are outline only)
    if (!h) return;
    b.userData.hl = C[h.cls]; b.userData.edges.material.color.set(C[h.cls]);
    if (!h.off) b.material.emissive.set(C[h.cls]).multiplyScalar(.28);
  };
  const pickCls = list => { const on = list?.find(x => !x.off) ?? list?.[0]; return on && {cls: on.cls, off: on.off}; };
  function paintEdits() {
    for (const [L, e] of Object.entries(edits)) {
      const lay = layout[L], {cls, off} = e, whole = !!e.hl.resid;        // tint the whole layer only when the residual stream itself is edited
      const tray = new THREE.Mesh(new THREE.PlaneGeometry(P - .6, STREAM.z * 2 + 4), new THREE.MeshBasicMaterial({color: C[cls], transparent: true, opacity: !whole ? 0 : off ? .05 : .16, depthWrite: false}));
      tray.rotation.x = -Math.PI / 2; tray.position.set((lay.x0 + lay.x1) / 2, .02, 0); tray.userData = {oid: `resid:${L}`}; world.add(tray); pick.push(tray);
      const outline = new THREE.LineLoop(new THREE.EdgesGeometry(new THREE.PlaneGeometry(P - .6, STREAM.z * 2 + 4)), off
        ? new THREE.LineDashedMaterial({color: C[cls], dashSize: .5, gapSize: .4}) : new THREE.LineBasicMaterial({color: C[cls]}));
      outline.rotation.x = -Math.PI / 2; outline.position.copy(tray.position); outline.position.y = .04; outline.computeLineDistances(); if (whole) world.add(outline);
      const r = pickCls(e.hl.resid);
      if (r) box((lay.x0 + lay.x1) / 2, STREAM.y - .02, 0, P - .2, .14, STREAM.z * 2 + .2, C[r.cls], {}).material.setValues({transparent: true, opacity: r.off ? .25 : .75});
      for (const m of Object.values(lay.mods)) {
        const h = pickCls(e.hl[m.m.name] || e.hl[m.kind]); if (!h) continue;
        const mesh = pick.find(o => o.userData.oid === `mod:${L}:${m.m.name}`); if (!mesh) continue;
        mesh.userData.hl = C[h.cls];
        mesh.userData.edges.material.color.set(C[h.cls]);
        if (!h.off) mesh.material.emissive.set(C[h.cls]).multiplyScalar(.28);
      }
      if (e.heads.length) { const a = modOf(L, 'attn'); if (a) label(new THREE.Vector3((a.x0 + a.x1) / 2, STREAM.y + a.dim.h, 0), [...new Set(e.heads)].join(' '), {cls: 'heads cl-ablate', dy: -22, when: lv => lv !== 'model'}); }
      e.badges.forEach((b, i) => label(new THREE.Vector3((lay.x0 + lay.x1) / 2, STREAM.y + 7.4, 0), b.text, {oid: b.oid, cls: `badge cl-${b.cls}${b.off ? ' off' : ''}`, dy: -i * 28, when: lv => lv !== 'model'}));
    }
  }

  // ---------- external modules: lane in front (main model) + ghost columns behind (other models/conditions)
  const graphs = {};                       // graph id -> loaded json | 'loading' | {error}
  function externals() {
    const shown = allArts().filter(a => SHOWN_TYPES.includes(a.type) && st.shown.has(a.id));
    const used = new Set(st.stack.map(iv => iv.params?.sae ?? iv.params?.transcoder).filter(x => x != null).map(Number));
    for (const a of allArts()) if (used.has(a.id) && !shown.includes(a)) shown.push(a);
    return shown.map(a => ({a, src: sourcesOf(a)})).filter(x => x.src.length && x.src.every(s => layout[s.layer]));
  }
  function buildExternals(ext) {
    const rotConds = rotOverlays().flatMap(o => { const c = artById(o.id)?.meta || {}; return [c.model_a, c.model_b]; }).map(rotCond).filter(c => c);
    const conds = [...new Set([...ext.flatMap(x => x.src.map(s => s.cond)).filter(c => !MAIN.has(c)), ...rotConds])];
    const colZ = c => MAIN.has(c) ? 0 : GHOST_Z * (conds.indexOf(c) + 1);
    conds.forEach(c => buildArch(colZ(c), true, `${condName(c)} — second model, drawn for the crosscoder`));
    ghostZ = conds.length ? colZ(conds.at(-1)) : 0;
    const named = new Set();
    for (const {src} of ext) for (const s of src) {
      const key = `${s.cond}|${s.layer}`; if (MAIN.has(s.cond) && !conds.length || named.has(key)) continue; named.add(key);
      const zc = colZ(s.cond);
      label(new THREE.Vector3(layout[s.layer].x0 + 1, 0, zc + (zc ? -STREAM.z - 1.5 : STREAM.z + 3.2)), MAIN.has(s.cond) ? `${st.model?.source ?? 'loaded model'} (loaded)` : condName(s.cond),
        {cls: `ghost-lbl${MAIN.has(s.cond) ? ' main' : ''}`, when: lv => lv !== 'model'});
    }
    for (const o of rotOverlays()) { const m = artById(o.id)?.meta || {}, l0 = (m.layers || []).find(l => layout[l]); if (l0 == null) continue;
      for (const c of [m.model_a, m.model_b].map(rotCond)) { const key = `${c}|${l0}`; if (!c || named.has(key)) continue; named.add(key);
        label(new THREE.Vector3(layout[l0].x0 + 1, 0, colZ(c) - STREAM.z - 1.5), condName(c), {cls: 'ghost-lbl', when: lv => lv !== 'model'}); } }
    const slots = laneSlots;
    let legendText = [];
    const later = [];
    for (const {a, src} of ext) {
      const oid = `art:${a.id}`, xs = src.map(s => sitePoint(s.layer, s.site).x), cx = (Math.min(...xs) + Math.max(...xs)) / 2;
      const zs = src.map(s => colZ(s.cond)), crossModel = zs.some(z => z !== 0);
      if (a.type === 'graph') { later.push([a, src]); continue; }
      let z;
      if (crossModel) z = (Math.min(...zs) + Math.max(...zs)) / 2;
      else { const key = Math.round(cx / P); slots[key] = (slots[key] ?? -1) + 1; z = LANE_Z + slots[key] * SLOT_Z; }
      const title = `${a.type} #${a.id}`, y0 = crossModel ? 7 : 0;
      box(cx, y0, z, a.type === 'clt' ? Math.max(4.6, Math.max(...xs) - Math.min(...xs)) : a.type === 'crosscoder' ? 4.6 : 3.8, 2.2, 2.4, C.ext, {oid, aria: `${title} ${a.name}`});
      label(new THREE.Vector3(cx, y0 + 2.4, z), `${title} · ${short(a.name, 22)}`, {oid, cls: `ext ext-${a.type}`, aria: `${title} ${a.name}`});
      if (a.type === 'clt') { buildCLTWires(a, src, z, y0, oid); continue; }
      src.forEach((s, i) => {
        const sp = sitePoint(s.layer, s.site, colZ(s.cond)), bp = new THREE.Vector3(cx + (i - (src.length - 1) / 2) * 1.2, y0 + 1.1, z + (sp.z > z ? 1.2 : -1.2));
        const out = s.dir === 'out';
        tube(arc(out ? bp : sp, out ? sp : bp, 2.2), out ? C.accent : C.mixed, .08);
        const mid = sp.clone().lerp(bp, .3); mid.y += 1.2;
        label(mid, out ? `writes ${s.site}` : `${a.type === 'crosscoder' ? `L${s.layer} ` : 'reads '}${s.site}${s.cond && !MAIN.has(s.cond) || crossModel ? '' : s.cond ? ' · ' + s.cond : ''}`, {cls: 'wire', dy: -i * 18, when: lv => lv !== 'model'});
      });
      if (src.some(s => s.dir)) legendText.push('grey tube = reads from the model · cyan tube = writes back');
      if (a.type === 'crosscoder') buildCCFeatures(a, src, colZ, y0 + 2.2);
    }
    // graphs: a lane of their own in front of every coder block (they used to share the first lane and get cut through)
    let gz = LANE_Z + (Math.max(-1, ...Object.values(slots)) + 1) * SLOT_Z;
    for (const [a, src] of later) gz = buildGraph(a, src, gz);
    frontZ = Math.max(frontZ, gz);
    legendText.push(...buildRotations(colZ));
    return legendText;
  }
  // ---------- rotation artifacts (fit_rotation): one tile per fitted layer. A tile is the pooled |R - I| (or |R|) as a texture; its border
  // encodes the held-out match % (thickness AND colour). across_models: between the two model columns; adjacent_layers: at the layer boundary.
  const rotOverlays = () => st.overlays.filter(o => o.kind === 'art' && !o.hidden && artById(o.id)?.type === 'rotation');
  const rotCond = c => MAIN.has(c ?? '') ? '' : c;
  function rotColor(pct) { return pct >= 90 ? '#0aac23' : pct >= 60 ? '#d28e05' : '#eb6263'; }
  function rotTexture(grid) {
    const n = grid.length, cv = document.createElement('canvas'); cv.width = cv.height = n;
    const ctx = cv.getContext('2d'), img = ctx.createImageData(n, n);
    const flat = grid.flat().map(v => Math.sqrt(Math.abs(v))).sort((a, b) => a - b), vmax = flat[Math.floor(flat.length * .99)] || 1;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const t = Math.min(1, Math.sqrt(Math.abs(grid[i][j])) / vmax), k = (i * n + j) * 4;        // dark -> accent blue -> white
      img.data[k] = 20 + 235 * Math.max(0, t * 2 - 1); img.data[k + 1] = 28 + 150 * t + 77 * Math.max(0, t * 2 - 1); img.data[k + 2] = 44 + 190 * t; img.data[k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const tex = new THREE.CanvasTexture(cv); tex.magFilter = THREE.NearestFilter; tex.minFilter = THREE.LinearFilter; tex.colorSpace = THREE.SRGBColorSpace; return tex;
  }
  const sphCache = {};                      // rotation id -> spheres.json | 'loading' | {missing: true}
  function fetchSph(id) {
    if (sphCache[id] === undefined) { sphCache[id] = 'loading'; api(`/api/artifacts/${id}/rotation/spheres`).then(j => { sphCache[id] = j; build(); }).catch(() => { sphCache[id] = {missing: true}; build(); }); }
    return typeof sphCache[id] === 'object' ? sphCache[id] : null;
  }
  store.on('rotspheres', id => { delete sphCache[id]; build(); });
  function buildRotations(colZ) {
    const out = [];
    let sphDrawn = false;
    for (const ov of rotOverlays()) {
      const a = artById(ov.id), data = fetchArt(ov.id, 'rotation');
      if (!data || data === 'loading' || data.error) continue;
      const cfg = data.config || {}, adj = cfg.mode === 'adjacent_layers', view = ov.view || 'rmi', size = adj ? 5 : 8;
      const ls = data.layers.filter(l => layout[l]), few = ls.length <= 6;
      const sph = (ov.tile || 'sphere') === 'sphere' ? fetchSph(ov.id) : null;
      ls.forEach(l => {
        const m = data.metrics?.layers?.[l], pct = 100 * (m?.map?.match ?? 0), idp = 100 * (m?.identity?.match ?? 0), rnp = 100 * (m?.random?.match ?? 0);
        const sel = st.rotSel?.id === ov.id && st.rotSel.layer === l, th = .12 + .5 * pct / 100, col = sel ? css('--accent') : rotColor(pct);
        const x = sitePoint(l, 'resid_post').x + (adj ? P / 2 : 0), z = adj ? -7 : (colZ(rotCond(cfg.model_a)) + colZ(rotCond(cfg.model_b))) / 2;
        const sd = sph?.layers?.[l];
        if (sd) {                                                      // a small sphere: the top rotation plane as a true 3D rotation
          const r = adj ? 1.5 : 2.3, cy = adj ? 3.6 : 4.8, g = new THREE.Group(); g.position.set(x, cy, z); world.add(g);
          const aria = `rotation #${ov.id} · layer ${l} · top plane rotates ${sd.deg[0].toFixed(0)}° (${sd.n_planes} planes) · held-out match ${pct.toFixed(1)}% (identity map ${idp.toFixed(1)}%, random ${rnp.toFixed(1)}%) — click for the full matrix and spheres`;
          const shell = new THREE.Mesh(new THREE.SphereGeometry(r, 24, 16), new THREE.MeshBasicMaterial({color: sel ? col : 0x3a4a68, transparent: true, opacity: sel ? .34 : .2, depthWrite: false}));
          shell.userData = {oid: `art:${ov.id}`, rot: {id: ov.id, layer: l, expand: true}, aria}; g.add(shell); pick.push(shell);
          const line = (pts, c, o = 1) => { const ln = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({color: c, transparent: o < 1, opacity: o})); g.add(ln); return ln; };
          line([new THREE.Vector3(0, -r * 1.3, 0), new THREE.Vector3(0, r * 1.3, 0)], 0xc9d1e0, .8);                                     // the fixed axis w
          const circ = (rad, a0, a1, c, rt) => { const pts = []; for (let i = 0; i <= 64; i++) { const t = a0 + (a1 - a0) * i / 64; pts.push(new THREE.Vector3(rad * Math.cos(t), 0, -rad * Math.sin(t))); }
            const tb = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 64, rt, 5), new THREE.MeshBasicMaterial({color: c})); g.add(tb); };
          circ(r, 0, 2 * Math.PI, rotColor(pct), r * (.012 + .03 * pct / 100));                                                          // the plane's great circle; colour/thickness = match %
          circ(r * 1.07, 0, sd.theta[0], '#d28e05', r * .035);                                                                          // arc length = the angle theta
          const nd = sel ? sd.pts[0].length : Math.min(5, sd.pts[0].length);
          for (let s = 0; s < nd; s++) {
            const q = sd.pts[0][s], A = q.slice(0, 3), B = q.slice(6, 9);
            line(latArc(A, sd.theta[0], 20).map(p => toXYZ(p, r)), RCOL.M, .8);
            for (const [p, c] of [[A, RCOL.A], [q.slice(3, 6), RCOL.M], [B, RCOL.B]]) { const d = new THREE.Mesh(new THREE.SphereGeometry(r * .05, 8, 6), new THREE.MeshBasicMaterial({color: c})); d.position.copy(toXYZ(p, r)); g.add(d); }
          }
          if (sel) label(new THREE.Vector3(x, cy + r * 1.45, z), `L${l} · ${pct.toFixed(0)}% · θ ${sd.deg[0].toFixed(0)}°`, {cls: 'rot sel', aria, when: lv => lv !== 'model'});
          sphDrawn = true; return;
        }
        const g = new THREE.Group(); g.position.set(x, adj ? 3 : 4, z); g.rotation.x = -1.2;
        const tile = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshBasicMaterial({map: rotTexture(data.thumbs[l][view === 'r' ? 'r' : 'rmi']), side: THREE.DoubleSide}));
        const aria = `rotation #${ov.id} · layer ${l} · held-out match ${pct.toFixed(1)}% (identity map ${idp.toFixed(1)}%, random rotation ${rnp.toFixed(1)}%) — click for the details`;
        tile.userData = {oid: `art:${ov.id}`, rot: {id: ov.id, layer: l}, aria}; g.add(tile); pick.push(tile);
        const bm = new THREE.MeshBasicMaterial({color: col});
        for (const [bx, by, bw, bh] of [[0, size / 2, size + th, th], [0, -size / 2, size + th, th], [-size / 2, 0, th, size + th], [size / 2, 0, th, size + th]]) {
          const b = new THREE.Mesh(new THREE.PlaneGeometry(bw, bh), bm); b.position.set(bx, by, .01); g.add(b);
        }
        world.add(g);
        if (few || sel) label(new THREE.Vector3(x, (adj ? 3 : 4) + size / 2 * Math.sin(1.2) + .8, z - size / 2 * Math.cos(1.2)), `L${l} · ${pct.toFixed(0)}%`, {cls: `rot${sel ? ' sel' : ''}`, aria, when: lv => lv !== 'model'});
        out.push(l);
      });
    }
    const leg = [];
    if (sphDrawn) leg.push(`rotation spheres: each sphere is the top rotation plane of that layer's R as a true 3D rotation about a fixed axis (vertical line) · yellow arc = the angle θ · green arcs = where the rotation carries a few held-out A states (blue dot → green dot), orange dot = B's real state · ring colour/thickness = held-out match % (green ≥ 90, amber ≥ 60, red below) · hover for numbers, click for the full matrix and all planes`);
    if (out.length) leg.push(`rotation tiles: brightness = |${rotOverlays().some(o => (o.view || 'rmi') === 'r') ? 'R' : 'R − I'}| pooled to 48×48 (bright = that part of the hidden state is moved) · border thickness and colour = held-out match % (green ≥ 90, amber ≥ 60, red below; the label carries the number) · click a tile for the details`);
    return leg;
  }
  function buildCLTWires(a, src, z, y0, oid) {
    const ls = [...new Set(src.map(s => s.layer))], sel = () => st.selection === oid;
    for (const s of src) {
      const sp = sitePoint(s.layer, s.site), out = s.dir === 'out';
      const bp = new THREE.Vector3(sp.x, y0 + (out ? .4 : 1.6), z - 1.2);     // straight drop from the block to the site
      tube([out ? bp : sp, out ? sp : bp], out ? C.accent : C.mixed, .05, {opacity: .8});
      label(sp.clone().lerp(bp, .5), out ? `L${s.layer} writes ${s.site}` : `L${s.layer} reads ${s.site}`, {cls: 'wire', dy: out ? 14 : 0, when: lv => lv !== 'model' && sel()});
    }
    label(new THREE.Vector3((sitePoint(ls[0], 'mlp_in').x + sitePoint(ls.at(-1), 'mlp_out').x) / 2, y0 + 2.4, z),
      `reads every MLP input, writes every MLP output, L${ls[0]}–L${ls.at(-1)} · select for per-layer labels`, {cls: 'wire', dy: -24, when: lv => lv !== 'model' && !sel()});
  }

  // ---------- crosscoder features: the latest crosscoder_features run's features as dots on a bar between the sources
  const runCache = {};                     // run id -> run detail | 'loading'
  const ccRuns = () => (st.runs || []).filter(r => r.tool === 'crosscoder_features' && r.status === 'done').slice(0, 10);
  function ccRunFor(ccId) {
    for (const r of ccRuns()) {
      const d = runCache[r.id];
      if (d === undefined) { runCache[r.id] = 'loading'; api(`/api/runs/${r.id}`).then(x => { runCache[r.id] = x; build(); }).catch(() => { runCache[r.id] = {}; }); return null; }
      if (d === 'loading') return null;
      if (d.inputs?.crosscoder === ccId && d.result?.table?.rows?.length) return d;
    }
    return null;
  }
  function buildCCFeatures(a, src, colZ, top) {
    if (src.length !== 2) return;
    const d = ccRunFor(a.id); if (!d) return;
    const t = d.result.table, col = n => t.columns.findIndex(c => String(c).startsWith(n));
    const iF = col('feature'), iR = col('rel_norm'), iQ = col('freq'), iC = col('top ctx 1');
    if (iF < 0 || iR < 0) return;
    const end = s => { const p = sitePoint(s.layer, s.site, colZ(s.cond)); return new THREE.Vector3(p.x, top + 3.2, p.z); };
    const A = end(src[0]), B = end(src[1]), along = B.clone().sub(A), perp = new THREE.Vector3(-along.z, 0, along.x).normalize();
    tube([A, B], C.edge, .05);
    const name = s => MAIN.has(s.cond) ? (st.model?.source ?? 'loaded') : condName(s.cond);
    label(A, `0 = only in ${name(src[0])}`, {cls: 'wire', when: lv => lv !== 'model'});
    label(A.clone().lerp(B, .5), '0.5 = shared', {cls: 'wire', when: lv => lv !== 'model'});
    label(B, `1 = only in ${name(src[1])}`, {cls: 'wire', when: lv => lv !== 'model'});
    const qs = t.rows.map(r => +r[iQ] || 0), qmax = Math.max(...qs, 1e-9);
    t.rows.forEach((r, k) => {
      const rb = Math.max(0, Math.min(1, +r[iR])), p = A.clone().lerp(B, rb).addScaledVector(perp, (k % 2 ? 1 : -1) * (.6 + .45 * Math.floor(k / 2)));
      const m = new THREE.Mesh(new THREE.SphereGeometry(.2 + .45 * Math.sqrt((+r[iQ] || 0) / qmax), 14, 10), mat(C.text));
      m.position.copy(p);
      m.userData = {oid: `run:${d.id}`, aria: `feature #${r[iF]} · rel_norm B ${(+r[iR]).toFixed(2)} · fires on ${((+r[iQ] || 0) * 100).toFixed(1)}% of tokens${iC >= 0 && r[iC] ? ` · e.g. ${short(String(r[iC]), 60)}` : ''} — click for the run`};
      world.add(m); pick.push(m);
    });
    legendShow.push(`crosscoder #${a.id}: dots = the ${t.rows.length} features of run #${d.id} (${d.inputs.mode}); place on the bar = share of the decoder in each source, size = how often it fires`);
  }
  let ccKey = null;
  store.on('runs', () => {
    const k = ccRuns().map(r => r.id).join();
    if (ccKey !== null && k !== ccKey && externals().some(x => x.a.type === 'crosscoder')) { ccKey = k; build(); } else ccKey = k;
  });

  // ---------- things drawn above the model (the "Above the model" list controls them): trajectory runs / logit-lens runs /
  // saved trajectory sets (lines in two stacked bands) and rotation artifacts (tiles between the lanes)
  // trajectories: each prompt is a path: x = the layer, height = PC1, depth = PC2 of the run's joint PCA; points carry the logit-lens top tokens.
  // logit lens: one line per run: height = P(target) (or the top-1 probability), points carry the top tokens of that layer.
  let focusSel = null, overTop = 0;         // focusSel: key of the focused line/path; overTop: highest y drawn (framing)
  const TRAJ_Y = 9, TRAJ_S = 3, LENS_H = 6;
  const artCache = {};                      // saved trajectory set / rotation id -> json | 'loading' | {error}
  let lastItems = [];                       // what the last build drew: [{ov, kind, color, ...}] (overlay list chips)
  function fetchArt(id, path) {
    if (artCache[id] === undefined) { artCache[id] = 'loading'; api(`/api/artifacts/${id}/${path}`).then(j => { artCache[id] = j; build(); }).catch(e => { artCache[id] = {error: e.message}; build(); }); }
    return artCache[id];
  }
  function overlayItems() {
    const out = [];
    for (const ov of st.overlays) {
      if (ov.kind === 'run') {
        const d = runCache[ov.id];
        if (d === undefined) { runCache[ov.id] = 'loading'; api(`/api/runs/${ov.id}`).then(x => { runCache[ov.id] = x; build(); }).catch(e => { runCache[ov.id] = {}; if (/404|not found|KeyError/i.test(String(e.message))) store.overlayRemove('run', ov.id); else build(); }); continue; }
        if (d === 'loading' || !d.tool || ov.hidden) continue;
        const kind = d.tool === 'layer_trajectory_3d' ? 'traj' : d.tool === 'logit_lens' ? 'lens' : null;
        if (kind) out.push({ov, kind, data: d.result?.data, label: `run #${ov.id}`, key: `r${ov.id}`});
      } else if (!ov.hidden && artById(ov.id)?.type === 'trajectory') {
        const j = fetchArt(ov.id, 'trajectory');
        if (j && j !== 'loading' && !j.error) j.items.forEach((it, i) => out.push({ov, kind: it.kind, data: it.data, label: `set #${ov.id}`, key: `a${ov.id}.${i}`}));
      }
    }
    return out;
  }
  function buildTraj(it) {
    const {data, label: src} = it;
    if (!data?.paths) { legendShow.push(`trajectory ${src} was recorded before 3D paths existed: open it and press Replay to draw it here`); return; }
    // centre every layer on the mean of all paths there: the drift all prompts share (PC1 is mostly norm growth) is already
    // the x axis, so what is left is how the prompts differ at that layer
    const L = Math.min(data.layers, nL()), mean = Array.from({length: L}, (_, l) => [0, 1].map(i => data.paths.reduce((a, p) => a + p.pcs[l][i], 0) / data.paths.length));
    const rel = data.paths.map(p => p.pcs.slice(0, L).map((c, l) => [c[0] - mean[l][0], c[1] - mean[l][1]]));
    // the spread between prompts grows ~100x from early to late layers, so each layer is scaled to its own spread
    const spread = Array.from({length: L}, (_, l) => Math.max(1e-9, ...rel.map(r => Math.max(Math.abs(r[l][0]), Math.abs(r[l][1])))));
    const at = (l, c) => new THREE.Vector3(sitePoint(l, 'resid_post').x, TRAJ_Y + c[0] / spread[l] * TRAJ_S, c[1] / spread[l] * TRAJ_S);
    it.color = data.colors?.[0] ?? C.accent;
    const ev = (data.explained_variance || []).map(x => `${(x * 100).toFixed(0)}%`);
    it.lines = [];
    data.paths.forEach((p, k) => {
      const fk = `${it.key}#${k}`, col = data.colors?.[p.prompt] ?? C.accent, dim = focusSel != null && focusSel !== fk, lit = focusSel === fk;
      const pts = rel[k].map((c, l) => at(l, c)), name = data.prompts[p.prompt] + (p.stack ? ' [stack]' : '');
      const t = tube(pts, col, lit ? .16 : p.stack ? .05 : .09, {opacity: dim ? .12 : p.stack ? .55 : .95});
      const hitT = tube(pts, col, .45, {opacity: 0});              // invisible fat twin: thin lines are hard to click
      hitT.material.depthWrite = false; hitT.userData = {focus: fk, aria: `"${short(name, 40)}" — click to focus this path`}; pick.push(hitT);
      t.userData = {focus: fk};
      pts.forEach((q, l) => {
        const s = new THREE.Mesh(new THREE.SphereGeometry(lit ? .26 : .18, 10, 8), new THREE.MeshBasicMaterial({color: col, transparent: dim, opacity: dim ? .12 : 1}));
        s.position.copy(q); world.add(s); pick.push(s);
        const lens = p.lens?.[l]?.map(x => JSON.stringify(x)).join(', ');
        s.userData = {focus: fk, aria: `"${short(name, 40)}" · L${l} (prompt spread here ${spread[l].toFixed(1)}) · PC1 ${p.pcs[l][0].toFixed(1)}, PC2 ${p.pcs[l][1].toFixed(1)}, PC3 ${p.pcs[l][2].toFixed(1)}${lens ? ` · would predict ${lens}` : ''} — click to focus this path`};
        if (lit && p.lens?.[l]) label(q, short(p.lens[l][0].trim() || '␣', 10), {cls: 'trajtok', dy: -6, when: lv => lv !== 'model'});
      });
      // direct label at the end (identity is never colour alone); text in text ink, a colour chip carries the series
      it.lines.push({fk, name, col});
      if (lit || (data.paths.length === 1 && lastItems.filter(i => i.kind !== 'rot').length === 1)) {      // end labels collide at full zoom: only the focused line (or a lone line) gets one; the overlay list is the legend
        const n = label(pts.at(-1), short(name, 28), {cls: 'trajlbl', dy: -8}); n.style.setProperty('--chip', col);
      }
    });
    legendShow.push(`trajectories (${src}): height = PC1 (${ev[0] ?? '?'}), depth = PC2 (${ev[1] ?? '?'}) of a joint PCA of the last token's residual, each layer centred on the mean of all prompts and scaled to its own spread (so: how the prompts are arranged; the spread itself grows ${(spread.at(-1) / spread[0]).toFixed(0)}x from L0 to L${L - 1}) · ` +
      `hover a point for what the model would predict at that layer · click a path to focus it (its top prediction shows at every layer) · thin = with the stack`);
  }
  function buildLens(it, li, n, base) {
    const {data, label: src} = it, col = it.color = OVER_COLORS[li % OVER_COLORS.length];
    if (!data?.last_top) { legendShow.push(`logit lens ${src} was recorded before per-layer top tokens were saved: open it and press Replay to draw it here`); return; }
    const L = Math.min(data.last_top.length, nL()), useT = !!data.target_prob?.length, tok = t => JSON.stringify(t);
    const val = l => Math.max(0, Math.min(1, useT ? data.target_prob[l] : data.last_top1_p[l]));
    const z = (li - (n - 1) / 2) * .9;                        // equal values of several runs must not hide each other
    const pts = Array.from({length: L}, (_, l) => new THREE.Vector3(sitePoint(l, 'resid_post').x, base + val(l) * LENS_H, z));
    const fk = `${it.key}`, dim = focusSel != null && focusSel !== fk, lit = focusSel === fk, name = short((data.prompt || '').replace(/\s+/g, ' ').trim() || src, 40);
    const t = tube(pts, col, lit ? .16 : .09, {opacity: dim ? .12 : .95}); t.userData = {focus: fk};
    const hitT = tube(pts, col, .45, {opacity: 0}); hitT.material.depthWrite = false;
    hitT.userData = {focus: fk, aria: `logit lens "${name}" — click to focus this line`}; pick.push(hitT);
    pts.forEach((q, l) => {
      const s = new THREE.Mesh(new THREE.SphereGeometry(lit ? .26 : .18, 10, 8), new THREE.MeshBasicMaterial({color: col, transparent: dim, opacity: dim ? .12 : 1}));
      s.position.copy(q); world.add(s); pick.push(s);
      const top = data.last_top[l].slice(0, 5).map(([tk, p]) => `${tok(tk)} ${(p * 100).toFixed(p < .1 ? 1 : 0)}%`).join(', ');
      s.userData = {focus: fk, aria: `logit lens "${name}" · L${l} · top: ${top}${useT ? ` · P(${tok(data.target)}) ${(data.target_prob[l] * 100).toFixed(1)}%, rank ${data.target_rank[l]}` : ''} — click to focus this line`};
      if (lit) label(q, short((data.last_top[l][0][0] || '').trim() || '␣', 10), {cls: 'trajtok', dy: -6, when: lv => lv !== 'model'});
    });
    it.lines = [{fk, name, col}];
    if (lit || lastItems.length === 1) { const e = label(pts.at(-1), name, {cls: 'trajlbl', dy: -8}); e.style.setProperty('--chip', col); }
    if (li === 0) {                                           // the band's scale, once
      const x0 = sitePoint(0, 'resid_post').x - 3.5, x1 = sitePoint(L - 1, 'resid_post').x + 1;
      tube([new THREE.Vector3(x0, base, 0), new THREE.Vector3(x1, base, 0)], C.edge, .03);
      tube([new THREE.Vector3(x0, base + LENS_H, 0), new THREE.Vector3(x1, base + LENS_H, 0)], C.edge, .015, {opacity: .5});
      label(new THREE.Vector3(x0, base, 0), '0%', {cls: 'wire', when: lv => lv !== 'model'});
      label(new THREE.Vector3(x0, base + LENS_H, 0), '100%', {cls: 'wire', when: lv => lv !== 'model'});
    }
    legendShow.push(`logit lens (${src}): height = ${useT ? `P(${tok(data.target)})` : 'top-1 probability'} at the last position after each layer · hover a point for the top tokens · click a line to label its top-1 token at every layer`);
  }
  function buildOverlays() {
    lastItems = overlayItems();
    const trajs = lastItems.filter(i => i.kind === 'traj'), lenses = lastItems.filter(i => i.kind === 'lens');
    overTop = 0;
    if (trajs.length) { trajs.forEach(buildTraj); overTop = TRAJ_Y + TRAJ_S; }
    if (lenses.length) { const base = trajs.length ? TRAJ_Y + TRAJ_S + 3 : 7.5; lenses.forEach((it, li) => buildLens(it, li, lenses.length, base)); overTop = base + LENS_H; }
  }
  // the overlay list: one row per thing drawn above the model
  const overName = ov => {
    if (ov.kind === 'run') { const d = runCache[ov.id], p = d?.inputs?.prompts ? `${d.inputs.prompts.split('\n').filter(Boolean).length} prompts` : '';
      return d?.tool === 'layer_trajectory_3d' ? `trajectories · run #${ov.id}${p ? ' · ' + p : ''}` : d?.tool === 'logit_lens' ? `logit lens · run #${ov.id} · ${short(String(d.inputs?.prompt ?? '').replace(/\s+/g, ' '), 26)}` : `run #${ov.id}`; }
    const a = artById(ov.id); return a ? `${a.type === 'trajectory' ? 'saved set' : a.type} #${a.id} · ${short(a.name, 26)}` : `artifact #${ov.id}`;
  };
  function renderOver() {
    const list = st.overlays, runs = list.filter(o => o.kind === 'run' && runCache[o.id]?.tool);
    overEl.hidden = !list.length;
    if (!list.length) { overEl.textContent = ''; return; }
    overEl.innerHTML = `<div class="so-h"><b>Above the model</b>${runs.length > 1 ? '<button data-act="saveall" title="Copy all run lines into one saved trajectory set">save all as set</button>' : ''}</div>` +
      list.map(ov => {
        const k = `${ov.kind}:${ov.id}`, it = lastItems.find(i => i.ov === ov), rot = ov.kind === 'art' && artById(ov.id)?.type === 'rotation';
        const chip = rot ? css('--accent') : (it?.color ?? css('--border-strong')), nm = overName(ov), isRun = ov.kind === 'run' && runCache[ov.id]?.tool;
        return `<div class="so-row${ov.hidden ? ' off' : ''}" data-k="${k}"><span class="so-chip" style="--chip:${chip}"></span>
          <button class="so-name" data-act="open" title="Open ${nm.replace(/"/g, '&quot;')} in the inspector">${nm.replace(/</g, '&lt;')}</button>
          ${rot ? `<button data-act="tile" title="Between the models: small spheres (top rotation plane as a 3D rotation) or flat matrix tiles">${(ov.tile || 'sphere') === 'sphere' ? 'spheres' : 'tiles'}</button>` : ''}
          ${rot && (ov.tile || 'sphere') === 'texture' ? `<button data-act="view" title="Tile colours: |R − I| (how far from no change) or |R| (the matrix itself)">${(ov.view || 'rmi') === 'rmi' ? '|R−I|' : '|R|'}</button>` : ''}
          ${isRun ? '<button data-act="save" title="Copy this run\'s lines into a saved trajectory set">save</button>' : ''}
          <button class="icon" data-act="eye" aria-pressed="${!ov.hidden}" aria-label="${ov.hidden ? 'Show' : 'Hide'} in the scene" title="${ov.hidden ? 'Show' : 'Hide'} (data is kept)">${ov.hidden ? '○' : '◉'}</button>
          <button class="icon" data-act="rm" aria-label="Remove from the scene" title="Remove from the scene (never deletes the run or artifact)">×</button></div>` +
          (ov.hidden ? '' : lastItems.filter(i => i.ov === ov).flatMap(i => i.lines || []).map(l => `<button class="so-line${focusSel === l.fk ? ' on' : ''}" data-act="focus" data-fk="${l.fk}" style="--chip:${l.col}" title="Click to focus this line (its label and top tokens show in the scene)"><span class="so-chip"></span>${short(l.name, 34).replace(/</g, '&lt;')}</button>`).join(''));
      }).join('');
  }
  overEl.addEventListener('click', async e => {
    const b = e.target.closest('button'), row = b?.closest('[data-k]');
    if (b?.dataset.act === 'saveall') { try { await store.saveTrajectorySet(st.overlays.filter(o => o.kind === 'run' && runCache[o.id]?.tool).map(o => o.id)); } catch (err) { toast(err.message, 'error'); } return; }
    if (b?.dataset.act === 'focus') { const fk = b.dataset.fk; focusSel = focusSel === fk ? null : fk; build(); return; }
    if (!b || !row) return;
    const [kind, id] = row.dataset.k.split(':'), ov = store.overlayOf(kind, +id), act = b.dataset.act;
    if (act === 'eye') store.overlayEye(kind, +id);
    else if (act === 'rm') { focusSel = null; store.overlayRemove(kind, +id); }
    else if (act === 'open') store.select(kind === 'run' ? `run:${id}` : `art:${id}`);
    else if (act === 'tile' && ov) { ov.tile = (ov.tile || 'sphere') === 'sphere' ? 'texture' : 'sphere'; store.emit('overlays', st.overlays); }
    else if (act === 'view' && ov) { ov.view = (ov.view || 'rmi') === 'rmi' ? 'r' : 'rmi'; store.emit('overlays', st.overlays); }
    else if (act === 'save') { b.disabled = true; try { await store.saveTrajectorySet([+id]); } catch (err) { toast(err.message, 'error'); b.disabled = false; } }
  });
  store.on('rotSel', () => build());
  store.on('overlays', () => { const before = overTop; focusSel = null; build(); if (overTop !== before) setTimeout(() => { if (overTop !== before) frameView(); }, 500); });   // data may still be loading: re-check once, then fit the bands in view
  // a trajectory / logit-lens run that just finished is drawn straight away (a new trajectory run replaces the earlier run's lines,
  // lens runs accumulate); runs that already existed at page load are not drawn by themselves
  const seenRun = {};
  store.on('runs', () => {
    for (const tool of ['layer_trajectory_3d', 'logit_lens']) {
      const done = (st.runs || []).filter(x => x.tool === tool && x.status === 'done').sort((a, b) => a.id - b.id), top = done.at(-1)?.id ?? 0;
      if (seenRun[tool] !== undefined) for (const r of done.filter(x => x.id > seenRun[tool])) {
        if (tool === 'layer_trajectory_3d') st.overlays = st.overlays.filter(o => !(o.kind === 'run' && runCache[o.id]?.tool === tool));
        store.overlayAdd('run', r.id);
        toast(`${tool === 'logit_lens' ? 'Logit-lens line' : 'Trajectories'} of run #${r.id} ${tool === 'logit_lens' ? 'is' : 'are'} drawn above the layers (list at the top left of the scene)`);
      }
      seenRun[tool] = Math.max(seenRun[tool] ?? 0, top);
    }
  });

  // ---------- graph highlight: click nodes (both ends = the path between them; one end = all its paths) or an edge
  let gsel = null;                         // {g: graph id, nodes: Set('s:i' | 'd:j'), edge: 'i-j' | null}
  const gparts = {};                       // graph id -> {nodes: {key: mesh}, edges: {'i-j': mesh}, pos, lift, g}
  function graphClick(u) {
    const id = (u.gnode ?? u.gedge).g;
    if (gsel?.g !== id) gsel = {g: id, nodes: new Set(), edge: null};
    if (u.gedge) { gsel.edge = gsel.edge === u.gedge.key ? null : u.gedge.key; gsel.nodes.clear(); }
    else { gsel.edge = null; const k = u.gnode.key; gsel.nodes.has(k) ? gsel.nodes.delete(k) : gsel.nodes.add(k); }
    if (!gsel.edge && !gsel.nodes.size) gsel = null;
    build();
  }
  function litSets(id) {
    const s = gsel?.g === id ? gsel : null, P = gparts[id]; if (!s || !P) return null;
    const N = new Set(s.nodes), E = new Set();
    if (s.edge) { const [i, j] = s.edge.split('-'); E.add(s.edge); N.add(`s:${i}`).add(`d:${j}`); }
    const S = [...s.nodes].filter(k => k[0] === 's').map(k => k.slice(2)), D = [...s.nodes].filter(k => k[0] === 'd').map(k => k.slice(2));
    if (S.length && D.length) S.forEach(i => D.forEach(j => E.add(`${i}-${j}`)));
    else for (const k of Object.keys(P.edges)) { const [i, j] = k.split('-'); if (S.includes(i) || D.includes(j)) { E.add(k); N.add(`s:${i}`).add(`d:${j}`); } }
    return {N, E};
  }
  function buildGraph(a, src, gz = LANE_Z) {
    const g = graphs[a.id];
    if (!g) { graphs[a.id] = 'loading'; api(`/api/artifacts/${a.id}/graph`).then(j => { graphs[a.id] = j; build(); }).catch(e => { graphs[a.id] = {error: e.message}; build(); }); }
    const oid = `art:${a.id}`, s0 = sitePoint(src[0].layer, src[0].site), s1 = sitePoint(src[1]?.layer ?? src[0].layer, src[1]?.site ?? 'resid_post');
    const n = Math.max(g?.src_feats?.length ?? 0, g?.dst_feats?.length ?? 0, 4), zEnd = gz + (n - 1) * 1.25;
    label(new THREE.Vector3((s0.x + s1.x) / 2, 0, zEnd + 2), `graph #${a.id} · ${short(a.name, 24)} · L${src[0].layer}→L${src[1]?.layer}`, {oid, cls: 'ext ext-graph', aria: `circuit graph #${a.id} ${a.name}`});
    if (!g || g === 'loading' || g.error) return zEnd + 5;
    const pos = (x, i) => new THREE.Vector3(x, .6, gz + i * 1.25), lift = Math.min(3.5, 1 + Math.abs(s1.x - s0.x) * .03);   // low arcs: high ones cross the coder blocks behind
    const P = gparts[a.id] = {nodes: {}, edges: {}, pos: {}, g};
    const labOf = k => k[0] === 's' ? (g.src_labels?.[+k.slice(2)] ?? g.src_feats[+k.slice(2)]) : (g.dst_labels?.[+k.slice(2)] ?? g.dst_feats[+k.slice(2)]);
    const node = (key, p, i) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(.38, 16, 12), mat(C.mixed, {transparent: true}));
      m.position.copy(p); m.userData = {oid, aria: `feature ${labOf(key)} — click to trace its paths`, gnode: {g: a.id, key}};
      world.add(m); pick.push(m); P.nodes[key] = m; P.pos[key] = p;
      if (i === 0) tube([new THREE.Vector3(p.x, STREAM.y, STREAM.z), new THREE.Vector3(p.x, p.y, p.z - .4)], C.edge, .05);
    };
    g.src_feats.forEach((f, i) => node(`s:${i}`, pos(s0.x, i), i));
    g.dst_feats.forEach((f, j) => node(`d:${j}`, pos(s1.x, j), j));
    const max = Math.max(...g.W.flat().map(Math.abs), 1e-9), sel = gsel?.g === a.id ? gsel : null;
    const picked = (i, j) => sel && (sel.edge === `${i}-${j}` || sel.nodes.has(`s:${i}`) && sel.nodes.has(`d:${j}`));
    g.W.forEach((row, i) => row.forEach((w, j) => {
      if (Math.abs(w) < max * .12 && !picked(i, j)) return;      // weak edges only when you asked for that exact pair
      const base = .35 + .6 * Math.abs(w) / max;
      const e = tube(arc(pos(s0.x, i), pos(s1.x, j), lift), w > 0 ? C.accent : C.text, .03 + .2 * Math.abs(w) / max, {opacity: Math.min(.99, base), oid});
      e.material.transparent = true;
      e.userData = {oid, base, w, aria: `edge ${labOf(`s:${i}`)} → ${labOf(`d:${j}`)} · weight ${w.toFixed(3)} — click to highlight`, gedge: {g: a.id, key: `${i}-${j}`}};
      P.edges[`${i}-${j}`] = e;
    }));
    label(pos(s0.x, -1), `L${src[0].layer} ${g.src_site ?? ''} · ${g.src_clt ? `CLT #${g.src_clt}` : `SAE #${g.src_sae}`} features`, {cls: 'wire', when: lv => lv !== 'model'});
    label(pos(s1.x, -1), `L${src[1].layer} ${g.dst_site ?? ''} · ${g.dst_clt ? `CLT #${g.dst_clt}` : `SAE #${g.dst_sae}`} features`, {cls: 'wire', when: lv => lv !== 'model'});
    legendShow.push(`graph #${a.id}: cyan = positive weight, white = negative · thickness = |weight| (${g.method ?? 'weights'}) · click a node (or one at each end) to trace paths, or click an edge · click empty space to clear`);
    // highlight: lit nodes/edges full strength + labelled, everything else of this graph dimmed
    const lit = litSets(a.id); if (!lit) return zEnd + 5;
    // few lit edges: weight at the edge's middle; many: on the label of the node it reaches (middles pile up)
    const many = lit.E.size > 4, deg = {}, nodeW = {};
    for (const k of lit.E) { const [i, j] = k.split('-'), w = P.edges[k]?.userData.w; if (w == null) continue;
      for (const n of [`s:${i}`, `d:${j}`]) { deg[n] = (deg[n] || 0) + 1; nodeW[n] = w; } }
    const fw = w => `${w >= 0 ? '+' : ''}${w.toFixed(3)}`;
    for (const [k, m] of Object.entries(P.nodes)) {
      const on = lit.N.has(k);
      m.material.opacity = on ? 1 : .12;
      if (on) { m.material.emissive.set(C.accent).multiplyScalar(.45);
        label(P.pos[k], short(String(labOf(k)), 34) + (many && deg[k] === 1 ? ` · w ${fw(nodeW[k])}` : ''), {cls: 'gfeat', dy: -8}); }
    }
    for (const [k, m] of Object.entries(P.edges)) {
      const on = lit.E.has(k);
      m.material.opacity = on ? 1 : .05;
      if (on && !many) {
        const [i, j] = k.split('-'), mid = arc(pos(s0.x, +i), pos(s1.x, +j), lift)[1];
        label(mid, `w ${m.userData.w >= 0 ? '+' : ''}${m.userData.w.toFixed(3)}`, {cls: 'gw'});
      }
    }
    if (sel && sel.nodes.size && !lit.E.size) legendShow.push('no edge between the picked features in this graph');
    return zEnd + 5;
  }

  // ---------- running builds (transcoder / SAE / crosscoder / graph): a dashed placeholder where the result will land
  const jobInputs = {};                    // run id -> inputs | 'loading'
  let jobLabels = {}, jobKey = '';
  const building = () => (st.jobs || []).filter(j => j.status === 'running' && BUILDS[j.tool]);
  function jobLayers(j) {
    const inp = jobInputs[j.run_id]; if (!inp || inp === 'loading') return [];
    if (j.tool === 'train_transcoder') return [+inp.layer, +(inp.out_layer >= 0 ? inp.out_layer : inp.layer), ...String(inp.more_layers || '').split(',').filter(x => x.trim()).map(Number)];
    if (j.tool === 'train_clt') return cltLayers({layers: String(inp.layers || '')});
    if (j.tool === 'clt_graph') return [+inp.src_layer, +inp.dst_layer].filter(Number.isFinite);
    if (j.tool === 'train_crosscoder') return String(inp.sources || '').split(/\n/).map(l => parseInt(l)).filter(Number.isFinite);
    if (j.tool === 'feature_graph') return [inp.src_sae, inp.dst_sae].map(id => { const a = artById(+id); return a ? sourcesOf(a)[0]?.layer : undefined; }).filter(Number.isFinite);
    if (j.tool === 'train_sae') { const m = artById(+inp.acts)?.meta; return m?.layer != null ? [+m.layer] : []; }
    return [];
  }
  const jobText = j => { const inp = jobInputs[j.run_id] || {};
    return `building ${BUILDS[j.tool]}${inp.name ? ` '${inp.name}'` : ''} · ${Math.round((j.progress || 0) * 100)}%${j.desc ? ` (${j.desc})` : ''}${j.eta ? ` · ~${Math.round(j.eta)} s left` : ''}`; };
  let seenJobs = null;                     // job ids present at page load are not "just started"
  function buildJobs() {
    const ids = building().map(j => j.id), firstRun = seenJobs === null; seenJobs ??= new Set(ids);
    jobLabels = {}; jobKey = building().map(j => j.id + (jobInputs[j.run_id] ? '+' : '')).join();
    for (const j of building()) {
      if (!(j.run_id in jobInputs)) {
        const fresh = !firstRun && !seenJobs.has(j.id); seenJobs.add(j.id);
        jobInputs[j.run_id] = 'loading';
        api(`/api/runs/${j.run_id}`).then(r => {
          jobInputs[j.run_id] = r.inputs || {}; build();
          const ls = jobLayers(j).filter(L => layout[L]), v = st.view;      // a build you just started: go to where it will land
          if (ls.length && fresh && v.level === 'layer' && (Math.min(...ls) < v.first || Math.max(...ls) > v.first + spanOf() - 1))
            setView({first: Math.min(...ls) - 1});
        }).catch(() => { jobInputs[j.run_id] = {}; });
        continue;
      }
      const ls = jobLayers(j).filter(L => layout[L]); if (!ls.length) continue;
      const xs = ls.map(L => (layout[L].x0 + layout[L].x1) / 2), cx = (Math.min(...xs) + Math.max(...xs)) / 2, key = Math.round(cx / P);
      laneSlots[key] = (laneSlots[key] ?? -1) + 1;
      const z = LANE_Z + laneSlots[key] * SLOT_Z, oid = `run:${j.run_id}`;
      const b = box(cx, 0, z, 3.8, 2.2, 2.4, C.ext, {oid, aria: jobText(j)});
      b.material.setValues({transparent: true, opacity: .3});
      b.userData.edges.material = new THREE.LineDashedMaterial({color: C.accent, dashSize: .35, gapSize: .25}); b.userData.edges.computeLineDistances();
      b.userData.hl = C.accent;
      ls.forEach(L => tube(arc(sitePoint(L, 'resid_post'), new THREE.Vector3(cx, 1.1, z - 1.2), 2.2), C.accent, .04, {opacity: .45}));
      jobLabels[j.id] = label(new THREE.Vector3(cx, 2.4, z), jobText(j), {oid, cls: 'ext building', aria: jobText(j)});
    }
  }
  store.on('jobs', () => {
    const key = building().map(j => j.id + (jobInputs[j.run_id] ? '+' : '')).join();
    if (key !== jobKey) return build();
    for (const j of building()) { const n = jobLabels[j.id]; if (n) { n.textContent = jobText(j); n.title = jobText(j); } }
    updateCtl();
  });
  store.on('newArtifacts', list => list.forEach(a => {
    const L = sourcesOf(a).map(x => x.layer).filter(Number.isFinite);
    toast(`${a.type} #${a.id}${a.name ? ` '${a.name}'` : ''} is ready${L.length ? ` — shown at ${[...new Set(L)].map(l => 'L' + l).join(', ')}` : ''}`, 'ok');
  }));


  // ---------- mixture-of-experts block: the router, every expert spread out above it, and one connection per expert.
  // Which experts the prompt's tokens actually went to is read from the routers during a real forward pass (/api/model/moe_routing).
  let moeKey = '', moeBusy = false;
  function ensureMoe() {
    const mv = st.moe, key = `${st.structure?.model?.source}|${mv.prompt}|${(st.stack || []).map(i => i.id + ':' + i.enabled).join()}`;
    if (moeKey === key || moeBusy) return;
    moeBusy = true; moeKey = key;
    api(`/api/model/moe_routing?prompt=${encodeURIComponent(mv.prompt)}`).then(d => { mv.data = d; moeBusy = false; mv.tok = Math.min(mv.tok < 0 ? 1e9 : mv.tok, d.tokens.length - 1); store.emit('moe', mv); })
      .catch(e => { moeBusy = false; mv.data = null; toast(`expert routing: ${e.message}`, 'err'); });
  }
  store.on('moe', () => build());
  function buildMoE(f, m) {
    const mi = m.m.moe, E = mi.num_experts, cx0 = (m.x0 + m.x1) / 2, y0 = STREAM.y + m.dim.h + 3.2;
    ensureMoe();
    const R = st.moe.data?.layers?.[f.layer], t = R ? Math.max(0, Math.min(st.moe.tok < 0 ? R.idx.length - 1 : st.moe.tok, R.idx.length - 1)) : -1;
    const chosen = new Map(R ? R.idx[t].map((e, i) => [e, R.w[t][i]]) : []);
    const big = E > 64, nc = Math.ceil(Math.sqrt(E * (big ? 3.2 : 1.8))), nr = Math.ceil(E / nc), ew = 1.1, eg = big ? .3 : .45, rowH = big ? 1.9 : 2.5, hy = y0 + 3.2;
    const rw = 3, rid = `mod:${f.layer}:${m.m.name}.${mi.router}`, eid = `mod:${f.layer}:${m.m.name}.${mi.experts}`;
    const rb = box(cx0, y0, 0, rw, 1.1, 1.6, C.attn, {oid: rid, aria: `L${f.layer} router: scores every expert for each token, keeps the top ${mi.top_k ?? '?'}`});
    rb.userData.router = true;
    markBox(rb, edits[f.layer]?.router);
    label(new THREE.Vector3(cx0, y0 + 1.1, 0), `router [${E} experts → top ${mi.top_k ?? '?'}]`, {oid: rid, cls: 'mod child'});
    tube([new THREE.Vector3(cx0, y0 + 1.1, 0), new THREE.Vector3(cx0, STREAM.y + m.dim.h, 0)], C.edge, .03);
    if (mi.shared) {                                              // a shared expert every token passes through
      const sid = `mod:${f.layer}:${m.m.name}.${mi.shared}`, sx = cx0 - rw / 2 - 3.2;
      box(sx, y0, 0, 2.4, 1.4, 1.6, C.norm, {oid: sid, aria: `L${f.layer} shared expert (always on)`});
      label(new THREE.Vector3(sx, y0 + 1.4, 0), 'shared expert (always on)', {oid: sid, cls: 'mod child'});
      tube([new THREE.Vector3(sx, y0 + 1.4, 0), new THREE.Vector3(cx0, STREAM.y + m.dim.h, 0)], C.edge, .03);
    }
    const tot = nc * (ew + eg) - eg;
    for (let e = 0; e < E; e++) {
      const col = e % nc, row = Math.floor(e / nc), cx = cx0 - tot / 2 + col * (ew + eg) + ew / 2, y = hy + row * rowH, w = chosen.get(e);
      const on = w != null, eb = box(cx, y, 0, ew, 1.2, 1.2, on ? C.accent : C.norm, {oid: eid, aria: `L${f.layer} expert ${e}${on ? `, weight ${w.toFixed(3)} for this token` : ''}`});
      eb.userData.expert = e; eb.userData.chosen = on;
      const hit = edits[f.layer]?.experts.get(e);
      if (!on) eb.material.setValues({transparent: true, opacity: hit ? .8 : R ? .35 : .8});
      markBox(eb, hit);
      if (!big || on) { const lb = label(new THREE.Vector3(cx, y + 1.2, 0), on ? `E${e} · ${w.toFixed(2)}` : `E${e}`, {oid: eid, cls: 'mod child', aria: `expert ${e}`}); lb.dataset.expert = e; }
      tube([new THREE.Vector3(cx0, y0 + 1.1, 0), new THREE.Vector3(cx, y, 0)], on ? C.accent : C.edge, on ? .05 + .22 * w : .015, {opacity: on ? .95 : (R ? .12 : .3)});
    }
    label(new THREE.Vector3(cx0, hy + nr * rowH + .2, 0), `L${f.layer} · ${E} experts${R ? ` · token ${t} ${JSON.stringify(st.moe.data.tokens[t])} → experts ${[...chosen.keys()].join(', ')}` : ''} (click an expert to see its weights)`, {cls: 'wire'});
    legendShow.push(R ? `experts: highlighted = the ${mi.top_k ?? ''} the router picked for the chosen token (thicker connection = larger router weight) · dim = not used for this token`
      : 'experts: reading the router for the prompt…');
    return {x: cx0, y: y0 - 1, w: Math.max(tot, rw + 8) + 8, top: hy + nr * rowH + 1.5};
  }

  // ---------- component level: the focused module's real children, exploded above it
  function buildChildren() {
    const f = st.view.focus; if (st.view.level !== 'component' || !f) return null;
    const m = layout[f.layer]?.mods[f.mod]; if (!m) return null;
    if (m.m.moe) return buildMoE(f, m);
    const kids = m.m.children || [];
    const size = c => Object.values(c.params || {}).reduce((s, sh) => s + (Array.isArray(sh) ? sh.reduce((a, b) => a * b, 1) : 0), 0);
    const ws = kids.map(c => Math.max(.6, Math.sqrt(size(c)) / 600)), gap = .9, total = ws.reduce((a, b) => a + b, 0) + gap * (kids.length - 1);
    let x = (m.x0 + m.x1) / 2 - total / 2;
    const y = STREAM.y + m.dim.h + 3.2;
    kids.forEach((c, i) => {
      const oid = `mod:${f.layer}:${c.name}`, h = size(c) ? 0.8 + Math.log10(size(c)) * .5 : .6, cx = x + ws[i] / 2;
      const b = box(cx, y, 0, ws[i], h, 1.6, C[c.kind === 'proj' ? 'attn' : 'norm'] ?? C.norm, {oid, aria: `L${f.layer} ${c.name} ${c.type} ${shape(c.params?.weight)}`});
      markBox(b, pickCls(edits[f.layer]?.hl[c.name]));
      tube([new THREE.Vector3(cx, y, 0), new THREE.Vector3((m.x0 + m.x1) / 2, STREAM.y + m.dim.h, 0)], C.edge, .03);
      label(new THREE.Vector3(cx, y + h, 0), `${c.name.split('.').pop()} ${shape(c.params?.weight)}`, {oid, cls: 'mod child', aria: `L${f.layer} ${c.name} ${c.type} ${shape(c.params?.weight)}`});
      x += ws[i] + gap;
    });
    if (m.kind === 'attn' && st.structure?.model?.n_heads) {                      // the block broken into its attention heads (click one: its q_proj rows open)
      const nh = st.structure.model.n_heads, hw = Math.max(.9, total / nh - .35), tot = nh * (hw + .35) - .35, hy = y + Math.max(...kids.map(c => size(c) ? 0.8 + Math.log10(size(c)) * .5 : .6), 1) + 2.6;
      const qp = kids.find(c => /q_proj$/.test(c.name))?.name || 'self_attn.q_proj';
      const mine = (edits[f.layer]?.heads || []).map(String);
      for (let h = 0; h < nh; h++) {
        const cx = (m.x0 + m.x1) / 2 - tot / 2 + h * (hw + .35) + hw / 2;
        const hb = box(cx, hy, 0, hw, 1.1, 1.2, C.attn, {oid: `mod:${f.layer}:${qp}`, aria: `L${f.layer} attention head ${h}`});
        hb.userData.head = h;
        if (mine.some(x => x.includes(`H${h}`) || x === String(h))) { hb.userData.edges.material.color.set(C.modified); hb.material.emissive.set(C.modified).multiplyScalar(.28); }
        const lb = label(new THREE.Vector3(cx, hy + 1.1, 0), `H${h}`, {oid: `mod:${f.layer}:${qp}`, cls: 'mod child', aria: `L${f.layer} attention head ${h}`}); lb.dataset.head = h;
      }
      label(new THREE.Vector3((m.x0 + m.x1) / 2, hy + 2.4, 0), `L${f.layer} · ${nh} attention heads (click one to see its weights)`, {cls: 'wire'});
      return {x: (m.x0 + m.x1) / 2, y: y - 1, w: Math.max(total, tot) + 8, top: hy + 3};
    }
    return {x: (m.x0 + m.x1) / 2, y: y - 1, w: total + 8};
  }

  // ---------- build the world (on data changes) and frame the camera (on view changes)
  let legendShow = [], childFrame = null, ghostZ = 0, frontZ = 0, laneSlots = {};
  function dispose(o) { o.traverse(c => { c.geometry?.dispose(); [].concat(c.material || []).forEach(m => { m.map?.dispose(); m.dispose(); }); }); }
  function build() {
    scene.remove(world); dispose(world); world = new THREE.Group(); scene.add(world);
    tip.hidden = true; hovered = null;
    labelsEl.textContent = ''; labels = []; pick = []; legendShow = []; ghostZ = 0; frontZ = 0; overTop = 0; laneSlots = {};
    if (!st.structure || !nL()) {
      labelsEl.innerHTML = `<div class="sc-empty"><b>${st.model?.loaded === false ? 'No model loaded' : 'Loading the model structure…'}</b><span>${st.model?.loaded === false ? 'Load a model from the model inspector (click the model name in the top bar).' : ''}</span></div>`;
      requestRender(); return;
    }
    makeLayout(); collectEdits(); settleEdits();
    buildArch(0, false);
    paintEdits();
    legendShow.push(...buildExternals(externals()));
    buildJobs();
    buildOverlays();
    childFrame = buildChildren();
    renderOver();
    legend.hidden = !legendShow.length; legend.textContent = [...new Set(legendShow)].join('  ·  ');
    legend.classList.toggle('open', legendOpen);
    legend.title = legendOpen ? 'Click to collapse' : 'Click to read the whole legend';
    markSelection(); updateCtl(); applySee(); applyResid(); requestRender();
  }
  function frameView(dir = null) {
    if (!nL()) return;
    const v = st.view, w = el.clientWidth || 800, h = el.clientHeight || 600, aspect = w / h, t = Math.tan(FOV * Math.PI / 360);
    let target, width, height = 12;
    if (v.level === 'model') { target = new THREE.Vector3(nL() * P / 2, 1, 2); width = nL() * P + 24; }
    else if (v.level === 'component' && childFrame) { target = new THREE.Vector3(childFrame.x, childFrame.y + (childFrame.top ? (childFrame.top - childFrame.y) / 2 : 0), 0); width = Math.max(16, childFrame.w); height = childFrame.top ? Math.max(20, (childFrame.top - childFrame.y) * 1.08 + 2) : 14; }
    else { const s = spanOf(); const front = Number.isFinite(frontZ) ? Math.max(0, frontZ - 14) : 0; target = new THREE.Vector3((clampFirst(v.first) + s / 2) * P, 1.8, 3 + ghostZ / 2 + front / 2); width = s * P + 8; height = 18 + Math.abs(ghostZ) + front * .6;
      if (overTop) { target.y += 5 + (overTop - 12) / 2; height += 9 + (overTop - 12); } }
    flyTo(target, Math.max(width / 2 / t / aspect, height / 2 / t) * 1.25, dir);
  }

  // ---------- labels: project each frame
  function placeLabels() {
    const w = stage.clientWidth, h = stage.clientHeight, lvl = st.view.level, v = new THREE.Vector3();
    for (const l of labels) {
      v.copy(l.p).project(camera);
      const vis = v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05 && l.when(lvl);
      l.node.hidden = !vis;
      if (vis) l.node.style.transform = `translate(${((v.x + 1) / 2 * w).toFixed(1)}px, ${((1 - v.y) / 2 * h + l.dy).toFixed(1)}px) translate(-50%, -100%)`;
    }
  }

  // ---------- selection, hover, picking
  const meshesOf = oid => pick.filter(m => m.userData.oid === oid && m.userData.edges);
  function markSelection() {
    for (const m of pick) if (m.userData.edges) m.userData.edges.material.color.set(m.userData.hl ?? C.edge);
    for (const m of meshesOf(st.selection)) m.userData.edges.material.color.set(C.accent);
    labelsEl.querySelectorAll('[data-oid]').forEach(n => n.classList.toggle('sel', n.dataset.oid === st.selection));
    requestRender();
  }
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  function hit(e) {
    const r = canvas.getBoundingClientRect();
    ndc.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
    ray.setFromCamera(ndc, camera);
    return ray.intersectObjects(pick, false)[0]?.object ?? null;
  }
  // the 3D point under the pointer: the first pickable object, else the horizontal plane through the orbit centre
  function hitPoint(e) {
    hit(e);
    const p = ray.intersectObjects(pick, false)[0]?.point;
    if (p) return p.clone();
    const out = new THREE.Vector3();
    return ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -controls.target.y), out) ? out : null;
  }
  function recentre(p) {                       // orbit around p from the same direction and distance
    if (!p) return;
    flyTo(p, camera.position.distanceTo(controls.target));
  }
  let down = null, hovered = null;
  canvas.addEventListener('pointerdown', e => { down = {x: e.clientX, y: e.clientY}; });
  canvas.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
    const o = hit(e), u = o?.userData;
    if (u?.focus != null) { focusSel = focusSel === u.focus ? null : u.focus; return build(); }   // focus one trajectory / lens line
    if (u?.gnode || u?.gedge) return graphClick(u);          // graph: trace paths instead of opening the inspector
    if (!o && (gsel || focusSel != null)) { gsel = null; focusSel = null; return build(); }          // empty space clears a graph highlight
    if (u?.rot) store.set('rotSel', u.rot);
    if (u?.oid) { pickedInScene = true; st.headHint = u.head != null ? {layer: +u.oid.split(':')[1], head: u.head} : null; st.expertHint = u.expert ?? null; store.select(u.oid); pickedInScene = false; }   // clicked in 3D: it is already in view, keep the camera
  });
  canvas.addEventListener('pointermove', e => {
    if (e.buttons) { tip.hidden = true; return; }
    const o = hit(e);
    canvas.style.cursor = o ? 'pointer' : '';
    if (o !== hovered) {
      if (hovered?.userData.edges && hovered.userData.oid !== st.selection) hovered.userData.edges.material.color.set(hovered.userData.hl ?? C.edge);
      if (o?.userData.edges && o.userData.oid !== st.selection) o.userData.edges.material.color.set(C.mixed);
      hovered = o; requestRender();
    }
    const text = o?.userData.aria;
    tip.hidden = !text;
    if (text) { const r = stage.getBoundingClientRect(); tip.textContent = text; tip.style.transform = `translate(${e.clientX - r.left + 14}px, ${e.clientY - r.top + 12}px)`; }
  });
  canvas.addEventListener('pointerleave', () => { tip.hidden = true; });
  canvas.addEventListener('dblclick', e => {
    const p = parseId(hit(e)?.userData.oid);
    if (p?.kind === 'mod' && !e.altKey) { store.select(`mod:${p.layer}:${p.path}`); setLevel('component'); }
    else recentre(hitPoint(e));                // anything else (sphere, line, empty floor): orbit around that point
  });
  labelsEl.addEventListener('click', e => { const n = e.target.closest('[data-oid]'); if (n) { st.headHint = n.dataset.head != null ? {layer: +n.dataset.oid.split(':')[1], head: +n.dataset.head} : null; st.expertHint = n.dataset.expert != null ? +n.dataset.expert : null; store.select(n.dataset.oid); } });
  labelsEl.addEventListener('dblclick', e => { const n = e.target.closest('[data-oid^="mod:"]'); if (n) setLevel('component'); });

  // wheel: slide along layers (accumulated so trackpads work); ctrl+wheel = zoom
  let acc = 0;
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const dy = e.deltaMode === 1 ? e.deltaY * 33.4 : e.deltaY;
    if (e.ctrlKey || st.view.level === 'model') {
      const d = camera.position.clone().sub(controls.target), k = Math.exp(dy * .0012);
      flyTo(controls.target.clone(), Math.max(6, Math.min(900, d.length() * k)));
      if (tween) tween.ms = reduced.matches ? 0 : 120;
      return;
    }
    acc += dy;
    const steps = Math.trunc(acc / 100); if (!steps) return;
    acc -= steps * 100;
    const v = st.view;
    if (v.level === 'component' && v.focus) { const L = Math.max(0, Math.min(nL() - 1, v.focus.layer + steps)); store.select(`mod:${L}:${v.focus.mod}`); setView({focus: {...v.focus, layer: L}}); }
    else setView({first: v.first + steps});
  }, {passive: false});

  // keyboard: arrows move focus between visible object labels (in x order), Enter activates, +/- level, Home reset
  el.addEventListener('keydown', e => {
    if (e.target.closest('input,select,textarea')) return;
    const vis = [...labelsEl.querySelectorAll('button:not([hidden])')].sort((a, b) => labelX(a) - labelX(b));
    const i = vis.indexOf(document.activeElement);
    if (['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp'].includes(e.key) && vis.length) {
      e.preventDefault();
      const n = vis[Math.max(0, Math.min(vis.length - 1, i + (/Right|Down/.test(e.key) ? 1 : -1)))];
      n.focus({preventScroll: true});
    } else if (e.key === '+' || e.key === '=') { e.preventDefault(); zoomLevel(1); }
    else if (e.key === '-') { e.preventDefault(); zoomLevel(-1); }
    else if (e.key === 'Home') { e.preventDefault(); reset(); }
    else if (/^[wasdqe]$/i.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) {   // WASD pans, Q/E down/up
      e.preventDefault();
      const dist = camera.position.distanceTo(controls.target), step = dist * .08, k = e.key.toLowerCase();
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0);
      const fwd = new THREE.Vector3().subVectors(controls.target, camera.position).setY(0).normalize();
      const mv = k === 'a' ? right.multiplyScalar(-step) : k === 'd' ? right.multiplyScalar(step)
        : k === 'w' ? fwd.multiplyScalar(step) : k === 's' ? fwd.multiplyScalar(-step)
        : new THREE.Vector3(0, k === 'e' ? step : -step, 0);
      controls.target.add(mv); camera.position.add(mv); controls.update(); requestRender();
    }
    else if (e.key === 'Escape' && (gsel || focusSel != null)) { e.preventDefault(); gsel = null; focusSel = null; build(); }
    else if (e.key === 'Escape' && st.view.level === 'component') { e.preventDefault(); setLevel('layer'); }
  });
  const labelX = n => labels.find(l => l.node === n)?.x ?? 0;
  labelsEl.addEventListener('focusin', e => {          // roving tab stop: the focused label is the scene's one tab stop
    const n = e.target.closest('[data-oid]'); if (!n) return;
    labelsEl.querySelectorAll('[tabindex="0"]').forEach(x => { if (x !== n) x.tabIndex = -1; }); n.tabIndex = 0;
  });

  function reset() { setView({level: 'layer', first: 0, span: SPAN, focus: null}); frameView(DIR0.clone()); }


  // ---------- "see through": blocks -> neuron activity images -> weight images -> blocks (top-bar button #btn-see)
  const SEE = ['blocks', 'neurons', 'weights'];
  let seeMode = 0, actData = null, actLoading = false; const wCache = {};
  const seeBtn = document.getElementById('btn-see');
  const bf16 = h => { const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff; return e === 0 ? s * m * 5.96e-8 : e === 31 ? 0 : s * (1 + m / 1024) * 2 ** (e - 15); };
  const unb64 = (b64, n) => { const bin = atob(b64), dv = new DataView(new ArrayBuffer(bin.length)); for (let i = 0; i < bin.length; i++) dv.setUint8(i, bin.charCodeAt(i)); return Float32Array.from({length: n}, (_, i) => bf16(dv.getUint16(i * 2, true))); };
  function imgTexture(vals, w, h, absmax) {
    const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d'), im = x.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const v = vals[i] ?? 0, t = Math.pow(Math.min(1, Math.abs(v) / absmax), 0.5), [r, g, b] = v >= 0 ? [70, 200, 255] : [255, 150, 60];
      im.data.set([18 + (r - 18) * t, 20 + (g - 20) * t, 28 + (b - 28) * t, 255], i * 4);
    }
    x.putImageData(im, 0, 0);
    const tex = new THREE.CanvasTexture(c); tex.magFilter = THREE.NearestFilter; tex.colorSpace = THREE.SRGBColorSpace; return tex;
  }
  const dims2 = n => [64, Math.ceil(n / 64)];
  // see-through textures for the parts of a mixture-of-experts block. weights: an expert box shows ITS matrix (one slice of the fused tensor), the router box
  // and the block show the router weights. neurons: an expert box shows its hidden activations for the chosen token, the router box its scores per expert.
  const moeAct = {};
  async function moeTexture(m, L, nm, mn) {
    const base = `model.layers.${L}.${nm.split('.')[0]}`, e = m.userData.expert, isRt = m.userData.router;
    try {
      if (seeMode === 2) {
        const first = Object.keys(mn.expert_params)[0];
        const pname = e != null ? (mn.fused ? `${base}.experts.${first}` : `${base}.experts.${e}.${first}`) : `${base}.${mn.router}.weight`, q = e != null && mn.fused ? `&expert=${e}` : '', key = pname + q;
        if (!wCache[key]) { const d = await api(`/api/model/tensor_img?name=${pname}&maxpx=96${q}`); wCache[key] = imgTexture(unb64(d.b64, d.h * d.w), d.w, d.h, d.absmax); }
        return wCache[key];
      }
      if (e != null) {                                                  // neurons of one expert
        const key = `${L}|${st.moe.prompt}|${st.moe.tok}`;
        moeAct[key] ??= api(`/api/model/moe_expert_act?layer=${L}&prompt=${encodeURIComponent(st.moe.prompt)}&token=${st.moe.tok}`);
        const d = await moeAct[key], vals = unb64(d.b64, d.n_experts * d.n).slice(e * d.n, (e + 1) * d.n);
        return imgTexture(vals, 64, Math.ceil(d.n / 64), d.absmax);
      }
      const r = st.moe.data?.layers?.[L]; if (!r) return null;               // router: its softmax score for every expert at the chosen token
      return imgTexture(Float32Array.from(r.probs_last), Math.min(64, r.probs_last.length), Math.ceil(r.probs_last.length / 64), Math.max(1e-6, ...r.probs_last));
    } catch (err) { toast(`expert view: ${err.message}`, 'err'); return null; }
  }
  async function applySee() {
    if (seeBtn) { seeBtn.textContent = `See through: ${SEE[seeMode]}`; seeBtn.setAttribute('aria-pressed', String(seeMode > 0)); }
    if (!seeMode || !pick.length) return;
    const myBuild = world;
    if (seeMode === 1 && !actData && !actLoading) {
      actLoading = true; toast('running one forward pass for the neuron images…');
      try { actData = await api('/api/model/act_img?prompt=' + encodeURIComponent('The capital of France is')); } catch (e) { toast(e.message, 'err'); seeMode = 0; }
      actLoading = false; if (world !== myBuild) return applySee();
    }
    const hd = st.structure?.head_dim || 128;
    for (const m of pick) {
      const o = m.userData.oid || ''; if (!o.startsWith('mod:')) continue;
      const [, L, nm] = o.split(':'), moeNode = st.structure?.layers?.[+L]?.modules?.find(x => x.moe && (nm === x.name || nm.startsWith(x.name + '.')))?.moe,
        kind = nm.startsWith('self_attn') ? 'attn' : (nm.startsWith('mlp') || moeNode) ? 'mlp' : /norm/.test(nm) ? 'norm' : null; if (!kind) continue;
      if (kind === 'norm') {                                        // a norm weight is a 2048-vector: drawn as the squarest grid (32 x 64)
        if (seeMode !== 2) continue;
        const pname = `model.layers.${L}.${nm}.weight`;
        if (!wCache[pname]) { try { const d = await api(`/api/model/tensor_img?name=${pname}&maxpx=96`); wCache[pname] = imgTexture(unb64(d.b64, d.h * d.w), d.w, d.h, d.absmax); } catch (e) { continue; } }
        if (world !== myBuild) return; m.material.map = wCache[pname]; m.material.color.set(0xffffff); m.material.needsUpdate = true; requestRender(); continue;
      }
      if (moeNode && (seeMode === 2 || (seeMode === 1 && (m.userData.expert != null || m.userData.router)))) {
        const tex = await moeTexture(m, +L, nm, moeNode); if (world !== myBuild) return;
        if (tex) { m.material.map = tex; m.material.color.set(0xffffff); if (m.userData.expert != null) m.material.setValues({transparent: true, opacity: m.userData.chosen ? 1 : .8}); m.material.needsUpdate = true; requestRender(); }
        continue;
      }
      const isHead = m.userData.head != null, h = m.userData.head;
      let tex = null;
      if (seeMode === 1 && actData?.layers[+L]) {                  // every box of the attention part shows the head activations, of the MLP part the neuron activations
        const d = actData.layers[+L][kind === 'attn' ? 'attn_heads' : 'mlp_neurons'];
        let vals = unb64(d.b64, d.n), n = d.n, mx = d.absmax;
        if (isHead && d.n === (st.structure?.model?.n_heads || 16) * hd) { vals = vals.slice(h * hd, (h + 1) * hd); n = hd; mx = Math.max(1e-6, ...vals.map(Math.abs)); }
        tex = imgTexture(vals, 64, Math.ceil(n / 64), mx);
      } else if (seeMode === 2) {                                   // every box shows its own weights; a module block shows its main weight
        const own = nm.includes('_proj') ? nm : kind === 'attn' ? 'self_attn.q_proj' : 'mlp.up_proj';
        const pname = `model.layers.${L}.${own}.weight`, key = isHead ? `${pname}#${h}` : pname;
        if (!wCache[key]) {
          try {
            const q = isHead ? `&r0=${h * hd}&rows=${hd}&cols=0` : '';
            const d = await api(`/api/model/tensor_img?name=${pname}&maxpx=96${q}`); wCache[key] = imgTexture(unb64(d.b64, d.h * d.w), d.w, d.h, d.absmax);
          } catch (e) { continue; }
        }
        tex = wCache[key];
      }
      if (world !== myBuild || !tex) { if (world !== myBuild) return; continue; }
      m.material.map = tex; m.material.color.set(0xffffff); m.material.needsUpdate = true; requestRender();
    }
  }
  seeBtn?.addEventListener('click', () => { seeMode = (seeMode + 1) % 3; if (seeMode === 1) actData = null; build(); });

  // ---------- residual stream as matrix tiles above every layer (top-bar "Residuals" eye). The prompt is the latest run's prompt, so it follows logit lens / generate.
  const residBtn = document.getElementById('btn-resid');
  let residOn = localStorage.getItem('wb.v2.resid') === '1', residData = null, residKey = '', residBusy = false;
  const doneId = () => (st.runs || []).find(x => x.status === 'done')?.id ?? 0;       // a run that is still running must not count: it would be cached before it finishes
  async function residPrompt() {
    for (const r of (st.runs || []).filter(x => x.status === 'done').slice(0, 8)) {
      try {
        const d = await api(`/api/runs/${r.id}`), p = d.inputs?.prompt ?? d.inputs?.prompt_a;
        if (typeof p !== 'string' || !p.trim()) continue;
        let cont = ''; const t = d.result?.table;                               // generate: the text it wrote (the stack row when there is one)
        if (r.tool === 'generate' && t?.rows?.length) { const k = t.columns.indexOf('output'); cont = String(t.rows.at(-1)[k >= 0 ? k : 1] ?? ''); }
        return {prompt: p, cont, chat: !!d.inputs?.chat, from: `run #${r.id} ${r.tool}`};
      } catch (e) { /* next */ }
    }
    return {prompt: 'The capital of France is', cont: '', chat: false, from: 'default prompt'};
  }
  let residStep = 0, residTimer = 0;
  const residBar = document.createElement('div'); residBar.className = 'sc-resid'; residBar.hidden = true; el.append(residBar);
  function residControls() {
    const d = residData; residBar.hidden = !(residOn && d && d.pos.length > 1);
    if (residBar.hidden) return;
    residBar.innerHTML = `<button type="button" data-r="play">${residTimer ? '⏸' : '▶'}</button><input type="range" min="0" max="${d.pos.length - 1}" value="${residStep}" aria-label="generation step"><span>step ${residStep}/${d.pos.length - 1} · <b>${esc((d.tokens[residStep] || '').trim() || '␣')}</b></span>`;
    residBar.querySelector('input').oninput = e => { residStep = +e.target.value; stopResid(); build(); };
    residBar.querySelector('[data-r=play]').onclick = () => { if (residTimer) stopResid(); else playResid(); residControls(); };
  }
  const esc = t => String(t).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
  function stopResid() { clearInterval(residTimer); residTimer = 0; }
  function playResid() {
    stopResid(); if (residStep >= residData.pos.length - 1) residStep = 0;
    residTimer = setInterval(() => { if (!residOn || !residData) return stopResid(); residStep++; if (residStep >= residData.pos.length - 1) { residStep = residData.pos.length - 1; stopResid(); } build(); }, 450);
  }
  async function applyResid() {
    if (residBtn) { residBtn.setAttribute('aria-pressed', String(residOn)); residBtn.textContent = `Residuals: ${residOn ? 'on' : 'off'}`; }
    if (!residOn) { stopResid(); residBar.hidden = true; return; }
    if (!st.structure || !nL()) return;
    const myBuild = world, key = `${doneId()}|${(st.stack || []).map(i => `${i.id}${i.enabled}`).join()}`;
    if (!residData || key !== residKey) {
      if (residBusy) return; residBusy = true;
      try {
        const {prompt, cont, from, chat} = await residPrompt();
        residData = await api(`/api/model/resid_seq?chat=${chat}&prompt=${encodeURIComponent(prompt)}&cont=${encodeURIComponent(cont)}`);
        residData.from = from; residKey = key; residStep = 0;
        if (residData.pos.length > 1) setTimeout(playResid, 300);               // a generate run: replay the generation, matrices updating with every token
      } catch (e) { toast(e.message, 'err'); residOn = false; residBusy = false; return applyResid(); }
      residBusy = false; if (world !== myBuild) return applyResid();
    }
    const d = residData, tok = d.tokens[residStep] ?? '';
    for (const l of layers()) {
      const e = d.layers[l.index]; if (!e) continue;
      const vals = unb64(e.b64, e.n * d.pos.length).subarray(residStep * e.n, (residStep + 1) * e.n), tex = imgTexture(vals, 64, Math.ceil(e.n / 64), e.p99);
      const x = (layout[l.index].x0 + layout[l.index].x1) / 2, tile = new THREE.Mesh(new THREE.PlaneGeometry(5, 2.6), new THREE.MeshBasicMaterial({map: tex, side: THREE.DoubleSide}));
      tile.position.set(x, STREAM.y + 9.5, 0); tile.rotation.x = -0.35; world.add(tile);
      label(new THREE.Vector3(x, STREAM.y + 11.2, 0), `L${l.index} resid · |x| ${e.norms[residStep].toFixed(0)}`, {cls: 'wire', when: lv => lv !== 'model'});
    }
    label(new THREE.Vector3(-4, STREAM.y + 9.5, 0), `residual stream (32×64 grid of the 2048 values) at "${tok.trim() || '␣'}" (${residStep === 0 ? 'last prompt token' : `generated token ${residStep}`}) · ${d.from} · colour clipped at the 99th percentile`, {cls: 'wire', when: lv => lv !== 'model'});
    residControls(); requestRender();
  }
  store.on('runs', () => { if (residOn && `${doneId()}` !== residKey.split('|')[0]) build(); });
  residBtn?.addEventListener('click', () => { residOn = !residOn; localStorage.setItem('wb.v2.resid', residOn ? '1' : '0'); build(); });
  // ---------- controls bar
  ctl.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.lvl) setLevel(b.dataset.lvl);
    else if (b.dataset.act === 'reset') reset();
    else if (b.dataset.act === 'back') setLevel('layer');
  });
  slider.addEventListener('input', () => setView({level: 'layer', first: +slider.value}));
  function buildsAway(a, b) {
    const away = building().flatMap(jobLayers).filter(L => L < a || L > b);
    return away.length ? ` · building at ${[...new Set(away)].map(L => 'L' + L).join(', ')} (out of view)` : '';
  }
  function updateCtl() {
    const v = st.view, n = nL();
    ctl.querySelectorAll('[data-lvl]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.lvl === v.level)));
    ctl.querySelector('[data-lvl=component]').disabled = !(modOfSel() || v.focus);
    ctl.querySelector('[data-act=back]').hidden = v.level !== 'component';
    slider.max = Math.max(0, n - spanOf()); slider.value = v.first; slider.disabled = v.level !== 'layer';
    const a = clampFirst(v.first), b = a + spanOf() - 1;
    const outside = v.level === 'layer' ? Object.keys(edits).map(Number).filter(L => L < a || L > b).length : 0;
    read.textContent = !n ? '' : v.level === 'model' ? `all ${n} layers` : v.level === 'component' ? `L${v.focus?.layer} · ${v.focus?.mod}` :
      `layers ${range(a, b)} of ${n}${outside ? ` · edits on ${outside} other layer(s)` : ''}${buildsAway(a, b)}`;
    const first = labelsEl.querySelector('button[data-oid]'); if (first && !labelsEl.querySelector('button[tabindex="0"]')) first.tabIndex = 0;
  }

  // ---------- live layer glow: while a job runs, the layer the model is computing glows warm orange.
  // The server records the layer each forward pass enters (/api/activity). Slow passes (big models, long prompts)
  // are shown as the real sampled layer; passes faster than we can poll are drawn as one sweep per forward pass,
  // paced by the measured passes per second (so the sweep speed is real, the exact phase is not).
  const GLOW = '#ffb347', glows = [0, 1, 2].map(k => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({color: GLOW, transparent: true, opacity: 0, depthWrite: false}));
    m.visible = false; m.renderOrder = 5; scene.add(m); return m;
  });
  let act = null, actPrev = null, rate = 0, glowTimer = null, glowRaf = null;
  function glowBox(m, L, op) {
    const lay = layout[L]; if (!lay) { m.visible = false; return; }
    const ms = Object.values(lay.mods), h = Math.max(2, ...ms.map(x => x.dim?.h || 0)) + .8, d = Math.max(STREAM.z * 2, ...ms.map(x => x.dim?.d || 0)) + .8;
    m.scale.set(lay.x1 - lay.x0, h, d); m.position.set((lay.x0 + lay.x1) / 2, STREAM.y + h / 2 - .5, 0);
    m.material.opacity = op; m.visible = op > .01;
  }
  function drawGlow() {
    glowRaf = null;
    const n = nL(); if (!act || act.layer == null || !n) { glows.forEach(g => g.visible = false); requestRender(); return; }
    // age keeps growing between polls (and after polling stops), so a stale reading always ends the glow
    const fresh = act.age != null && act.age + (performance.now() - act.recv) / 1000 < 1.5;
    if (!fresh) { glows.forEach(g => g.visible = false); requestRender(); return; }
    let L;
    if (rate * n > 25) {                                    // too fast to sample: sweep once per pass at the measured rate
      const per = Math.max(.35, 1 / rate);                   // never faster than 0.35 s per sweep (readable)
      L = Math.floor(((performance.now() / 1000) % per) / per * n);
      if (glowRaf) cancelAnimationFrame(glowRaf);
      glowRaf = requestAnimationFrame(drawGlow);
    } else L = act.layer;
    [0, 1, 2].forEach(k => glowBox(glows[k], L - k, [.38, .18, .08][k]));   // a short fading trail behind the current layer
    requestRender();
  }
  async function pollActivity() {
    try {
      const a = await api('/api/activity'), t = performance.now();
      if (!glowTimer) return;                 // a reply that arrives after the job ended must not restart the glow
      a.recv = t;
      if (actPrev && a.forwards > actPrev.forwards) rate = (a.forwards - actPrev.forwards) / Math.max(.05, (t - actPrev.t) / 1000);
      else if (actPrev && a.forwards === actPrev.forwards) rate *= .5;
      actPrev = {forwards: a.forwards, t}; act = a;
    } catch { act = null; }
    if (!glowRaf) drawGlow();
  }
  function glowSync() {
    const busy = (st.jobs || []).some(j => j.status === 'running');
    if (busy && !glowTimer) { actPrev = null; rate = 0; glowTimer = setInterval(pollActivity, 150); pollActivity(); }
    if (!busy && glowTimer) { clearInterval(glowTimer); glowTimer = null; act = null; if (glowRaf) cancelAnimationFrame(glowRaf); glowRaf = null; drawGlow(); }
  }
  store.on('jobs', glowSync);

  // ---------- reveal: bring the selected object into view (layer level), widening the span for multi-layer objects
  function layersOfSel(id) {
    const p = parseId(id); if (!p) return [];
    if (p.kind === 'mod' || p.kind === 'resid') return [p.layer];
    if (p.kind === 'iv') return [].concat(st.stack.find(i => i.id === p.id)?.layer ?? []);
    if (p.kind === 'art') { const a = artById(p.id); return a ? (a.type === 'lora' ? a.meta?.layers ?? [] : sourcesOf(a).map(s => s.layer)) : []; }
    return [];
  }
  let pickedInScene = false;
  function reveal() {
    const sp = parseId(st.selection), sa = sp?.kind === 'art' ? artById(sp.id) : null;
    if (sa && OVERLAY_TYPES.includes(sa.type) && !store.isShown(sa)) store.overlayAdd('art', sa.id);
    if (sa && SHOWN_TYPES.includes(sa.type) && !st.shown.has(sa.id)) store.toggleShown(sa.id);   // selecting it = see it
    markSelection(); updateCtl();
    if (pickedInScene) return;
    const ls = layersOfSel(st.selection).filter(L => layout[L]); if (!ls.length || st.view.level === 'model') return;
    const lo = Math.min(...ls), hi = Math.max(...ls), v = st.view;
    if (v.level === 'component' && parseId(st.selection)?.kind === 'mod') return;
    const span = Math.max(3, Math.min(nL(), hi - lo + 1));
    if (lo >= v.first && hi <= v.first + spanOf() - 1 && (sp?.kind !== 'art' || span === spanOf())) return;   // artifacts: frame them snugly
    setView({level: 'layer', span, first: lo - Math.floor((span - (hi - lo + 1)) / 2)});
  }

  // ---------- hooks for the other modules
  store.anchorOf = id => {
    const n = labelsEl.querySelector(`[data-oid="${CSS.escape(id)}"]:not([hidden])`);
    const ms = meshesOf(id);
    if (!ms.length) return n?.getBoundingClientRect() ?? null;
    const b = new THREE.Box3(); ms.forEach(m => b.expandByObject(m));
    const r = canvas.getBoundingClientRect(), xs = [], ys = [];
    for (const x of [b.min.x, b.max.x]) for (const y of [b.min.y, b.max.y]) for (const z of [b.min.z, b.max.z]) {
      const v = new THREE.Vector3(x, y, z).project(camera); xs.push(r.left + (v.x + 1) / 2 * r.width); ys.push(r.top + (1 - v.y) / 2 * r.height);
    }
    return new DOMRect(Math.min(...xs), Math.min(...ys), Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  };

  let lastView = '';
  function onView() {
    const key = JSON.stringify(st.view);
    if (key === lastView) return; lastView = key;
    const needsBuild = st.view.level === 'component' || childFrame;
    if (needsBuild) build(); else updateCtl();
    frameView();
  }
  new ResizeObserver(() => {
    const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); requestRender();
  }).observe(stage);
  let framed = false;
  const rebuild = () => { build(); if (!framed && nL()) { framed = true; frameView(DIR0.clone()); } };
  ['structure', 'stack', 'shown', 'artifacts', 'activeLoras', 'queue'].forEach(ev => store.on(ev, rebuild));
  let training = '';                       // rebuild when a directly-run training starts or ends
  store.on('jobs', () => { const k = (st.jobs || []).filter(j => j.tool === 'train_moe' && j.status === 'running').map(j => j.id).join(); if (k !== training) { training = k; rebuild(); } });
  store.on('view', onView);
  store.on('selection', reveal);
  store.on('layout', () => requestRender());
  rebuild();
}
