// The scene: the real model as a WebGL world (UI_SPEC.md "Scene", revisions 1 + 2). three.js is vendored locally.
// x = along the layers, y = up, z = toward the viewer. Modules from /api/model/structure stand on the residual
// stream in measured order. Edits colour their layer in place; transcoders/SAEs/graphs sit in a lane in front of
// the model, wired to the exact sites they read/write; a crosscoder over another model/condition brings that model
// in as a ghosted second architecture behind the first. Text + keyboard targets are DOM labels projected each frame.
import * as THREE from '../vendor/three.module.js';
import {unb64, imgCanvas} from './viewkit.js';
import {OrbitControls} from '../vendor/OrbitControls.js';
import {unitsText, hasUnits, isDit, store, parseId, editClass, OVERLAY_TYPES, PLE, layerItems, addPoints, normName, weightKey} from './store.js';
import {isFile, blockTag, groupName, inGroup, planFile, fileWeight, fileName} from './modelfile.js';
import {pendingItems} from './queue.js';
import {api} from './api.js';
import {toast} from './ui.js';
import {legendPanel, SW} from './legend.js';
import {latArc, toXYZ, COL as RCOL} from './rotview.js';

const P = 12;                                                   // layer pitch along x
const STREAM = {y: 9, z: 2.2};                                // stream top height, half depth
const DIM = {norm: {w: 0.7, h: 1.5, d: 2.6}, attn: {w: 3.4, h: 3.8, d: 3.4}, mlp: {w: 3.9, h: 4.6, d: 3.4}, group: {w: 3.2, h: 2.1, d: 4.4},
  cross: {w: 3.4, h: 3.8, d: 3.4}, mod: {w: 2.4, h: 2.9, d: 3.2}, other: {w: 2.4, h: 2.4, d: 3}};      // cross, mod, other: view-only files
const PLATE = new Set(['attn', 'mlp', 'cross', 'mod', 'other']), LATENT = 12;      // drawn as a plate; the gap between a VAE's encoder and decoder
const LANE_Z = 8.5, SLOT_Z = 4, GHOST_Z = -30;
const FOV = 35, MS = 450;
const SLAB = {h: 18, d: 15, w: 1};                              // a layer seen from far away: a thin plate across the stream
const IMG = 14;                                                 // side of the picture plane in the vision column (its right edge stays where the old 7-wide plane ended, so it grows leftwards, clear of V0)
const IMG_DIR = new THREE.Vector3(0, .1, 1);                   // close-up of the picture: straight on, a touch from above
const VIS = {z: -20, y: 5, pitch: 3, endX: -23, projX: -17, h: 10, d: 8};   // vision column of a vision-language model: behind the language model, running into the projector, which feeds the embedding
const VIS_COLOR = '#7fc8e8';
const CELL = .55;                                                 // world size of one perforation cell on a face
const SPAN = matchMedia('(max-width: 760px)').matches ? 1 : 3;   // layers in view at the start: one fits a phone
const DIR0 = new THREE.Vector3(-0.62, 0.5, 1).normalize();    // default view direction: three-quarter, from the front-left, a little above
const DIRC = new THREE.Vector3(-0.7, 0.42, 0.85).normalize();  // opening a block: front-left, a little above: rings of heads/experts read as ellipses, later layers sit to the right (not behind)
const MAIN = new Set(['', 'base', 'current']);
const LORA_KIND = {q: 'q_proj', k: 'k_proj', v: 'v_proj', o: 'o_proj', gate: 'gate_proj', up: 'up_proj', down: 'down_proj'};
const SHOWN_TYPES = ['transcoder', 'clt', 'sae', 'vae', 'crosscoder', 'graph'];
const BUILDS = {train_transcoder: 'transcoder', train_clt: 'cross-layer transcoder', clt_graph: 'graph', train_sae: 'SAE', train_vae: 'VAE', train_crosscoder: 'crosscoder', feature_graph: 'graph'};
const EXPERT_COLORS = ['#9fd27a', '#f2a6c8', '#f3c46d', '#7fc8e8', '#c9a7f2', '#ff8c6e', '#6fe0c4', '#e8e2d0'];   // expert e is always colour e % 8: fibres, dots and the readout agree
const OVER_COLORS = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];   // fixed series order (validated on the dark surface)
// a VAE is an hourglass of three pieces (encoder plate, small latent box, decoder plate) in a blue nothing else uses: [x offset, w, h, d]
export const VAE_COLOR = '#26397a', VAE_PARTS = [[-1.5, .7, 2.2, 2.4], [0, .8, .8, .9], [1.5, .7, 2.2, 2.4]];
export const VAE_LEGEND = {title: 'VAEs', rows: [[SW.vae, 'Blue hourglass', 'a VAE: encoder plate, small latent box, decoder plate; one line reads its input point, one writes its output point']]};
const reduced = matchMedia('(prefers-reduced-motion: reduce)');

const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const short = (s, n) => s.length > n ? s.slice(0, n - 1) + '…' : s;
const shape = v => Array.isArray(v) ? `[${v.join('×')}]` : String(v ?? '');
const Ln = L => isFile() ? blockTag(L) : `L${L}`;
const range = (a, b) => a === b ? Ln(a) : `${Ln(a)}–${Ln(b)}`;
const condName = c => c.startsWith('model:') && /-Base$/i.test(c) ? `${c.slice(6)} (pretrained)` : c;
const headsOf = iv => { const h = iv.params?.heads ?? iv.params?.head; return h == null ? [] : (Array.isArray(h) ? h : String(h).split(/[,\s]+/)).filter(x => x !== '').map(x => 'H' + x); };

// One white rounded cell on a dark grout line, tiled over every face: it reads as a perforated plate and carries the glow.
let _cell = null, _glow = null;
function cellCanvas(grout, cell, r) {
  const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d');
  g.fillStyle = grout; g.fillRect(0, 0, 64, 64); g.fillStyle = cell; g.beginPath(); g.roundRect(9, 9, 46, 46, r); g.fill();
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}
const cellTexture = () => _cell ??= cellCanvas('#050505', '#2a2a2a', 12);          // dark glass with a faint inset cell
const glowTexture = () => _glow ??= cellCanvas('#000000', '#ffffff', 12);          // cells only: this is what lights up in the block's colour
/** a bright version of a block colour (its glow / outline); greys stay grey */
function glowOf(color, l = .66) {
  const c = new THREE.Color(color), h = {}; c.getHSL(h); if (h.s > .08) h.s = Math.max(h.s, .5); return c.setHSL(h.h, h.s, Math.max(h.l, l));
}
function cellUV(g, w, h, d) {                                     // scale each face's UVs so the cells keep one world size
  const uv = g.attributes.uv, dims = [[d, h], [d, h], [w, d], [w, d], [w, h], [w, h]];
  for (let f = 0; f < 6; f++) for (let v = 0; v < 4; v++) { const i = f * 4 + v; uv.setXY(i, uv.getX(i) * Math.max(1, dims[f][0] / CELL), uv.getY(i) * Math.max(1, dims[f][1] / CELL)); }
}
const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const FLOW = {uTime: {value: 0}};                                 // one clock for every moving light
// the bay opening (component view): (x where the opened slot starts, the room it gains, how much of that room is still closed). z = 0: no warp.
const SPLIT = {value: new THREE.Vector3()};
const WARP_GLSL = `uniform vec3 uSplit;
  vec3 warpP(vec3 p) { if (uSplit.z > 0.) { float s = uSplit.x, e = max(uSplit.y, 1e-4), o = uSplit.z;
    if (p.x >= s + e) p.x -= o; else if (p.x > s) p.x = s + (p.x - s) * (e - o) / e; } return p; }`;
const warpX = x => { const {x: s, y: e, z: o} = SPLIT.value; return o <= 0 ? x : x >= s + e ? x - o : x > s ? s + (x - s) * (e - o) / e : x; };

/** Bloom without the addons: scene -> half-float target, bright pass, three blur scales, added back on the screen. */
export class Glow {
  constructor(renderer) {
    this.r = renderer; this.strength = 0.45; this.threshold = 1.0;
    this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2)); this.quad.frustumCulled = false;
    const vs = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }';
    const mk = (fs, u) => new THREE.ShaderMaterial({uniforms: u, vertexShader: vs, fragmentShader: fs, depthTest: false, depthWrite: false});
    this.bright = mk('uniform sampler2D t; uniform float th; varying vec2 vUv; void main(){ vec3 c = texture2D(t, vUv).rgb; float l = max(c.r, max(c.g, c.b)); gl_FragColor = vec4(c * smoothstep(th, th + .6, l), 1.); }', {t: {value: null}, th: {value: this.threshold}});
    this.blur = mk('uniform sampler2D t; uniform vec2 d; varying vec2 vUv; void main(){ vec3 c = texture2D(t, vUv).rgb * .227; c += (texture2D(t, vUv + d * 1.385).rgb + texture2D(t, vUv - d * 1.385).rgb) * .316; c += (texture2D(t, vUv + d * 3.23).rgb + texture2D(t, vUv - d * 3.23).rgb) * .070; gl_FragColor = vec4(c, 1.); }', {t: {value: null}, d: {value: new THREE.Vector2()}});
    this.comp = mk('uniform sampler2D s, b0, b1, b2; uniform float k; varying vec2 vUv; void main(){ vec3 c = texture2D(s, vUv).rgb + (texture2D(b0, vUv).rgb + texture2D(b1, vUv).rgb * .8 + texture2D(b2, vUv).rgb * .6) * k; gl_FragColor = vec4(c, 1.);\n#include <colorspace_fragment>\n }', {s: {value: null}, b0: {value: null}, b1: {value: null}, b2: {value: null}, k: {value: this.strength}});
    this.rt = null; this.mips = [];
  }
  size() {
    const v = this.r.getDrawingBufferSize(new THREE.Vector2()), w = Math.max(2, v.x | 0), h = Math.max(2, v.y | 0);
    if (this.rt && this.rt.width === w && this.rt.height === h) return;
    this.rt?.dispose(); this.mips.forEach(m => { m.a.dispose(); m.b.dispose(); });
    const t = {type: THREE.HalfFloatType, depthBuffer: false};
    this.rt = new THREE.WebGLRenderTarget(w, h, {type: THREE.HalfFloatType, samples: 4});
    this.mips = [2, 4, 8].map(f => ({a: new THREE.WebGLRenderTarget(Math.max(2, w / f | 0), Math.max(2, h / f | 0), t), b: new THREE.WebGLRenderTarget(Math.max(2, w / f | 0), Math.max(2, h / f | 0), t)}));
  }
  dispose() { this.rt?.dispose(); this.mips.forEach(m => { m.a.dispose(); m.b.dispose(); }); this.rt = null; this.mips = []; }
  pass(mat, target) { this.quad.material = mat; this.r.setRenderTarget(target); this.r.render(this.quad, this.cam); }
  render(scene, camera) {
    this.size(); const r = this.r;
    r.setRenderTarget(this.rt); r.render(scene, camera);
    this.bright.uniforms.t.value = this.rt.texture; this.pass(this.bright, this.mips[0].a);
    let src = this.mips[0].a;
    this.mips.forEach((m, i) => {
      if (i) { this.blur.uniforms.t.value = src.texture; this.blur.uniforms.d.value.set(1 / src.width, 0); this.pass(this.blur, m.b); this.blur.uniforms.t.value = m.b.texture; this.blur.uniforms.d.value.set(0, 1 / m.b.height); this.pass(this.blur, m.a); }
      else { this.blur.uniforms.t.value = m.a.texture; this.blur.uniforms.d.value.set(1 / m.a.width, 0); this.pass(this.blur, m.b); this.blur.uniforms.t.value = m.b.texture; this.blur.uniforms.d.value.set(0, 1 / m.b.height); this.pass(this.blur, m.a); }
      src = m.a;
    });
    const u = this.comp.uniforms; u.s.value = this.rt.texture; u.b0.value = this.mips[0].a.texture; u.b1.value = this.mips[1].a.texture; u.b2.value = this.mips[2].a.texture; u.k.value = this.strength;
    this.pass(this.comp, null);
  }
}
const ease = k => k < .5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;

function ivText(iv) {
  const p = iv.params || {};
  let t;
  if (iv.kind === 'ablate_heads') t = headsOf(iv).length ? `ablate ${headsOf(iv).join(',')}` : 'ablate heads';
  else if ((iv.kind === 'add' || iv.kind === 'set_proj') && p.coef != null && typeof p.direction === 'string') t = `${iv.kind === 'add' ? 'add' : 'set'} ${p.coef}·${p.direction.replace(/^vector:/, 'v')}`;
  else if (iv.kind === 'expert_scale') t = `L${iv.layer} expert ${p.expert}${p.factors ? '' : ` ×${p.factor}`}`;
  else t = iv.label && iv.label !== iv.kind ? `${iv.kind} ${iv.label}` : iv.kind;
  return short(t, 28) + (iv.enabled ? '' : ' · off');
}

/** Where an external artifact reads/writes: [{layer, site, cond, dir}] */
const cltLayers = m => { const l = m.layers; if (Array.isArray(l) && l.length === 2 && l[1] - l[0] > 1) return Array.from({length: l[1] - l[0] + 1}, (_, i) => +l[0] + i);
  return Array.isArray(l) ? l.map(Number) : typeof l === 'string' ? l.split(',').flatMap(part => (([a, b]) => Array.from({length: (b ?? a) - a + 1}, (_, i) => a + i))(part.trim().split('-').map(Number))).filter(Number.isFinite) : []; };   // '4-8', '21,22,23' or '4-6, 8'
const isVisSite = x => typeof x === 'string' && (x.startsWith('vis_') || x === 'proj_out');       // a site of the vision encoder / projector (VLMs): not a language-model layer
const sourcesOf = a => sourcesRaw(a).map(s => isVisSite(s.site) ? {...s, vis: true} : s);          // vis: anchored to a vision block (layer = block index) or the projector
function sourcesRaw(a) {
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
  if (a.type === 'vae') { const site = m.in_site || m.site || 'resid_post', out = !m.out_site || m.out_site === 'same' ? site : m.out_site;
    return [{layer: +m.layer, site, cond: '', dir: 'in'}, {layer: +(m.out_layer >= 0 ? m.out_layer : m.layer), site: out, cond: '', dir: 'out'}]; }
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
      <button class="icon" data-act="flow" aria-pressed="${!reduced.matches}" aria-label="Animate the data flow" title="Moving light on the fibres and along the stream (off = still picture)">✦</button>
      <button data-act="trace" aria-pressed="false" title="Playhead: sweep through the layers, with the logit-lens predictions of each layer (shown on its own when a logit-lens run is drawn)">Trace</button>
      <button data-act="legend" aria-pressed="false" title="What the colours, dots and lines mean, and the mouse and keys (?)">Legend</button>
      <button data-act="back" hidden aria-label="Back to layer view" title="Back (Escape)">← Back</button>
      <span class="sc-lbl" aria-hidden="true">layer</span>
      <input type="range" min="0" max="0" value="0" aria-label="First layer in view" title="Slide along the layers">
      <span class="sc-read" aria-live="polite"></span>
    </div>
    <div class="sc-play" hidden>
      <div class="sp-card" aria-live="polite"></div>
      <div class="sp-lens" hidden><span></span> <button type="button" data-p="lens" title="Open the Logit lens tool with this prompt">Open Logit lens</button></div>
      <div class="sp-bar">
        <button class="icon" data-p="toggle" aria-label="Play: sweep a light through the layers" title="Play / pause (Space)">▶</button>
        <button class="icon" data-p="prev" aria-label="Previous layer" title="Previous layer ([)">‹</button>
        <button class="icon" data-p="next" aria-label="Next layer" title="Next layer (])">›</button>
        <input class="sp-scrub" type="range" min="0" max="0" value="0" aria-label="Layer shown in the readout">
        <button data-p="speed" title="Speed">1×</button>
        <span class="sp-read"></span>
      </div>
    </div>
    <div class="sc-over" hidden></div>
    <div class="sc-note" role="status" hidden></div>
    <div class="sc-stage"><canvas aria-hidden="true"></canvas><div class="sc-labels"></div><div class="sc-tip" hidden></div></div>`;
  const stage = el.querySelector('.sc-stage'), canvas = stage.querySelector('canvas'), labelsEl = stage.querySelector('.sc-labels');
  const tip = stage.querySelector('.sc-tip'), note = el.querySelector('.sc-note'), overEl = el.querySelector('.sc-over');
  const legend = legendPanel(el, el.querySelector('[data-act=legend]'));
  const ctlEl = el.querySelector('.sc-ctl');            // on a narrow screen the toolbar wraps: keep the list below its last row
  try { new ResizeObserver(() => { overEl.style.top = `${Math.max(56, ctlEl.offsetTop + ctlEl.offsetHeight + 4)}px`; }).observe(ctlEl); } catch (e) { /* no ResizeObserver: the CSS position */ }
  const playEl = el.querySelector('.sc-play'), spCard = playEl.querySelector('.sp-card'), spScrub = playEl.querySelector('.sp-scrub'), spRead = playEl.querySelector('.sp-read');
  const ctl = el.querySelector('.sc-ctl'), slider = ctl.querySelector('input'), read = ctl.querySelector('.sc-read');
  const fresh = st.view.span === 4;                           // the store's untouched default: open on the whole model instead
  st.view = {first: 0, focus: null, ...st.view, span: fresh ? SPAN : st.view.span, level: fresh ? 'model' : st.view.level};

  // ---------- three.js setup
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(css('--bg'));
  scene.fog = new THREE.FogExp2(css('--bg'), 0.0011);
  let glow = null; { const ex = renderer.extensions; if (ex.has('EXT_color_buffer_float') || ex.has('EXT_color_buffer_half_float')) glow = new Glow(renderer); }          // no half-float targets: plain rendering
  const floor = new THREE.GridHelper(1200, 200, 0x3a3835, 0x1c1b19); floor.position.set(300, -0.6, 0); floor.material.transparent = true; floor.material.opacity = .55; scene.add(floor);
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.5, 4000);
  camera.position.copy(DIR0).multiplyScalar(60);
  scene.add(new THREE.HemisphereLight(0xf1ece2, 0x0a0a0a, 1.35));
  const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(-40, 80, 60); scene.add(sun);
  const controls = new OrbitControls(camera, canvas);
  controls.enableZoom = false;                                   // the wheel is handled below: smooth dolly towards the point under the cursor
  controls.minDistance = 2; controls.maxDistance = 3000;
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
    stream: '#171716', norm: '#2d2b28', attn: '#43303a', mlp: '#2b3a2d', group: '#4a3c22', cross: '#35304f', mod: '#1f3d43', other: '#3a3834', io: '#2f2d2a', ext: '#222220', edge: css('--block-edge'),
    accent: css('--accent'), steer: css('--steer'), modified: css('--modified'), ablate: css('--ablate'), mixed: css('--text-2'), text: css('--text'),
  });
  readColours();

  // ---------- render on demand + camera tween
  let need = false, tween = null, camTouch = -1e9, framedAt = 0, animOn = !reduced.matches, animReq = false, lastDraw = 0;
  const requestRender = () => { if (!need) { need = true; requestAnimationFrame(frame); } };
  const draw = () => { if (glow) { try { glow.render(scene, camera); return; } catch (e) { glow.dispose(); glow = null; renderer.setRenderTarget(null); } } renderer.render(scene, camera); };
  function frame(now) {
    need = false;
    if (tween) {
      const k = tween.ms ? Math.max(0, Math.min(1, (now - tween.t0) / tween.ms)) : 1, e = ease(k);
      controls.target.lerpVectors(tween.a.t, tween.b.t, e);
      camera.position.lerpVectors(tween.a.p, tween.b.p, e);
      camera.lookAt(controls.target);
      if (k < 1) requestRender(); else tween = null;
    }
    if (animOn) { FLOW.uTime.value = now / 1000; tickJobs(now / 1000); } lastDraw = now;
    if (!tween && st.view.level === 'layer' && camTouch > framedAt) updateCtl();
    draw();
    placeLabels();
    startAnim();
  }
  // moving light: its own ~30 fps loop that only redraws the canvas (labels move only with the camera); paused with the tab
  function animTick(now) {
    animReq = false;
    if (!animOn || document.hidden || st.vaeView || !flowShown()) return;     // st.vaeView: covered by a VAE's own view
    if (!need && now - lastDraw >= 30) { lastDraw = now; FLOW.uTime.value = now / 1000; tickJobs(now / 1000); draw(); }
    animReq = true; requestAnimationFrame(animTick);
  }
  let jobAnims = [];                                              // per-frame animators of the blocks for jobs that are building something
  const tickJobs = t => { for (const f of jobAnims) f(t); };
  const flowShown = () => !!(fibres?.visible || streamFlow?.visible || jobAnims.length);   // (the playhead has its own loop)
  function startAnim() { if (animOn && !animReq && flowShown()) { animReq = true; requestAnimationFrame(animTick); } }
  store.on('vaeView', () => startAnim());
  reduced.addEventListener?.('change', () => { animOn = !reduced.matches; if (!animOn) setPlaying(false); startAnim(); requestRender(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) startAnim(); });
  function flyTo(target, dist, dir = null) {
    const d = (dir ?? camera.position.clone().sub(controls.target)).normalize();
    tween = {t0: performance.now(), ms: reduced.matches ? 0 : MS, a: {t: controls.target.clone(), p: camera.position.clone()},
             b: {t: target.clone(), p: target.clone().add(d.multiplyScalar(dist))}};
    requestRender();
  }
  controls.addEventListener('change', () => { if (!tween) requestRender(); });
  // the user taking the camera (wheel, drag, WASD) always wins: it cancels a running fly-to, and automatic re-framing that was scheduled
  // earlier (a timer, a tool result arriving) is dropped if the user has touched the camera since
  const userCam = () => { tween = null; camTouch = performance.now(); };
  const autoFly = fn => { if (performance.now() - camTouch > 2500) fn(); };
  canvas.addEventListener('pointerdown', () => { if (performance.now() - enteredAt > 450) userCam(); }, {capture: true});      // not the second press of a double-click into a layer: it would stop the flight half way
  el.sceneDebug = () => ({cam: camera.position.toArray(), target: controls.target.toArray(), frontZ, ghostZ, view: {...st.view}, bay: bay && {L: bay.L, mod: bay.mod, s: bay.s, W: bay.W, extra: bay.extra}, split: SPLIT.value.toArray(), open: OPEN.value,
    wide: world.children.map((o, i) => { const b = new THREE.Box3().setFromObject(o), z = b.getSize(new THREE.Vector3()); return {i, t: o.type, vis: o.visible, trough: o === trough, x0: +b.min.x.toFixed(1), x1: +b.max.x.toFixed(1), y: +((b.min.y + b.max.y) / 2).toFixed(1), z: +((b.min.z + b.max.z) / 2).toFixed(1), w: +z.x.toFixed(1), h: +z.y.toFixed(1), d: +z.z.toFixed(1), oid: o.userData?.oid}; }).filter(o => o.w > 30)});

  // ---------- view state (shared contract: level/first/span/focus)
  const layers = () => hasUnits(st.structure) ? [] : st.structure?.layers || [];      // a UNet is drawn by unet.js, an image VAE by imgvae.js
  const nL = () => layers().length;
  const dit = () => isDit(st.structure);                     // an image transformer: blocks like a text model's, no words to read them with
  const noRun = () => isFile() || dit();                      // what needs a forward pass on a prompt of text is hidden
  const spanOf = () => Math.max(1, Math.min(st.view.span || 3, nL()));
  const itemsOf = L => layerItems(layers()[L]?.modules || []);                    // the layer's parts as drawn (Gemma's per-layer-embedding modules are one box)
  const itemName = (L, name) => itemsOf(L).find(m => m.kind === 'group' && m.children.some(c => c.name === name))?.name ?? name;
  const crowded = (s = st.structure) => layerItems(s?.layers?.[0]?.modules || []).length > 5;      // many parts per layer: fewer layers in view, so each has room
  const defSpan = s => crowded(s) ? Math.min(2, SPAN) : SPAN;
  const clampFirst = f => Math.max(0, Math.min(f, nL() - spanOf()));
  const setView = patch => {
    const v = {...st.view, ...patch};
    if (v.level === 'layer') v.first = clampFirst(v.first);
    if (v.level !== 'component') v.focus = null;
    store.set('view', v);
  };
  const allArts = () => Object.values(st.artifacts || {}).flat();
  const artById = id => allArts().find(a => a.id === id);
  const modOfSel = () => { const p = parseId(st.selection); return p?.kind === 'mod' ? {layer: p.layer, mod: itemName(p.layer, p.path.split('.')[0])} : null; };
  function setLevel(level) {               // leaving an opened block folds it back first (the unfold in reverse), then changes level
    if (st.view.level === 'component' && level !== 'component') return closeThen(() => setLevelNow(level));
    setLevelNow(level);
  }
  function setLevelNow(level) {
    const v = st.view;
    if (level === 'component') {
      const f = modOfSel() ?? v.focus;
      if (f && layers()[f.layer]) setView({level, focus: f});
    } else if (level !== v.level) setView({level, first: v.focus ? v.focus.layer - 1 : v.first});
  }
  const zoomLevel = dir => { const o = ['model', 'layer', 'component'], i = o.indexOf(st.view.level) + dir; if (i >= 0 && i < 3) setLevel(o[i]); };

  // ---------- layout (world coordinates)
  const layout = {};                     // layer -> {x0, x1, mods: {name: {x0, x1, w0, kind, dim, ring}}}
  let bay = null;                        // component view: the opened block's plan + where it sits {L, mod, s, W, extra, nodes, edges, hi, lo, halfD, ...}
  const xEnd = () => nL() * P + (bay?.extra ?? 0) + (latentAt() >= 0 ? LATENT : 0);                 // x where the last layer ends (the bay pushes it right)

  const latentAt = () => isFile() ? layers().findIndex((l, i, a) => i && l.side === 'decoder' && a[i - 1].side === 'encoder') : -1;      // a VAE: the first decoder block
  let latentX = null;
  // ---------- the opened block's bay: its real parts in left-to-right stages along the stream: tap -> projections (fanned above / below)
  // -> per-projection ops (q_norm, act_fn, ...) -> heads ring | experts -> output plate -> add ring. Planned BEFORE the layout, so the layer is
  // widened by exactly the room the parts need. Positions are bay-local: u = x from the slot's left edge, y = height above the stream, z.
  const BAY = {padL: 1.4, padR: 2.0, tap: .6, step: 2.6, gap: 3.0, lift: 3.4, th: .6, pw: 1.8, nw: 1.0, ow: 3.0, lab: 1.1};
  const OUT_RE = /^(o_proj|out_proj|c_proj|down_proj|dense|dense_4h_to_h|fc2|fc_out|wo|w2)$/;
  const leaf = c => c.name.split('.').pop();
  function fanSlots(n) {                 // [y, z] of n parallel parts: above the stream first, then below, 2.2 apart in z (boxes are 1.8)
    if (n <= 0) return [];
    if (n === 1) return [[BAY.lift, 0]];
    if (n === 2) return [[BAY.lift, 0], [-BAY.lift, 0]];
    if (n === 3) return [[BAY.lift, 0], [-BAY.lift, 1.2], [-BAY.lift, -1.2]];
    const up = Math.ceil(n / 2), dn = n - up, zs = (k, i) => (i - (k - 1) / 2) * 2.2;
    return [...Array.from({length: up}, (_, i) => [BAY.lift, zs(up, i)]), ...Array.from({length: dn}, (_, i) => [-BAY.lift, zs(dn, i)])];
  }
  const extent = nodes => ({hi: Math.max(1.5, ...nodes.map(n => n.y + n.h / 2 + (n.under ? 0 : n.lo || 0))) + BAY.lab, lo: Math.max(1.5, ...nodes.map(n => n.h / 2 - n.y + (n.under ? n.lo || 0 : 0))) + BAY.lab,
                            halfD: Math.max(1.5, ...nodes.map(n => Math.abs(n.z) + n.d / 2)) + .4});
  function planChain(mm) {                       // a grouped side branch (Gemma's per-layer input): its real modules one after another above the stream
    const nodes = [], edges = [], step = 3.6;
    mm.children.forEach((c, i) => {
      const big = c.kind === 'proj';
      nodes.push({key: c.name, c, role: 'post', u: BAY.padL + 1 + i * step, y: BAY.lift, z: 0, w: big ? BAY.th : .4, h: big ? BAY.pw : BAY.nw, d: big ? BAY.pw : BAY.nw, col: i, lo: (i % 2) * 1.1, under: false});
      edges.push({a: i ? mm.children[i - 1].name : 'tap', b: c.name, stage: i, str: .7});
    });
    edges.push({a: mm.children.at(-1).name, b: 'ring', stage: mm.children.length, str: .85});
    return {nodes, edges, W: BAY.padL + 1 + (mm.children.length - 1) * step + BAY.padR + 1, cols: mm.children.length - 1, stages: mm.children.length, ...extent(nodes), lo: 4.2};
  }
  function planBay(mm, nHeads) {                 // nHeads: the head count of a module that is not in the language model (the vision encoder); else the language model's
    if (isFile()) return planFile(mm, BAY, extent);
    if (mm.moe) return planMoE(mm);
    if (mm.kind === 'group') return planChain(mm);
    const kids = (mm.children || []).filter(c => c.kind !== 'rotary' && (Object.keys(c.params || {}).length || c.kind === 'act' || c.kind === 'proj'));   // dropouts etc. carry nothing (a projection whose weight is nested, e.g. a clippable linear, still is a part)
    if (!kids.length) return null;                                   // a norm / a leaf module: nothing to unfold, the plate stays
    const outs = kids.filter(c => (OUT_RE.test(leaf(c)) || (dit() && /to_out(\.0)?$|\.out$|proj\.o$|\.ffn_down$/.test(c.name))) && (c.params?.weight || c.kind === 'proj'));
    const projs = kids.filter(c => !outs.includes(c) && (c.params?.weight || c.kind === 'proj') && c.kind !== 'norm');
    const posts = kids.filter(c => !outs.includes(c) && !projs.includes(c));
    const nodes = [], edges = [], by = {}, add = n => { nodes.push(n); by[n.key] = n; return n; }, pre = c => dit() ? leaf(c).split('_').pop() : leaf(c).split('_')[0];      // norm_q belongs to to_q
    let u = BAY.padL + 1;
    for (let i = 0; i < projs.length; i += 6) {                      // projections: columns of at most 6
      const chunk = projs.slice(i, i + 6), sl = fanSlots(chunk.length);
      if (i) u += BAY.step;
      chunk.forEach((c, k) => add({key: c.name, c, role: 'proj', u, y: sl[k][0], z: sl[k][1], w: BAY.th, h: BAY.pw, d: BAY.pw, col: 0, under: sl[k][0] < 0}));
    }
    const lastOf = {};                                                 // projection -> the node its output leaves from (its norm / activation when it has one)
    for (const c of projs) { lastOf[c.name] = c.name; edges.push({a: 'tap', b: c.name, stage: 0, str: .6}); }
    if (posts.length) {
      if (projs.length) u += BAY.step;
      let free = 0;
      for (const p of posts) {
        const src = projs.find(q => pre(q) === pre(p)) ?? (p.kind === 'act' ? projs.find(q => /gate|w1|fc1|c_fc|h_to_4h/.test(leaf(q))) ?? projs[0] : null);
        const ok = !!src && lastOf[src.name] === src.name, at = ok ? by[src.name] : null, y = at ? at.y : -(BAY.lift + 2.4 * ++free);
        add({key: p.name, c: p, role: 'post', u, y: !ok && dit() ? -(BAY.lift + 2.4) : y, z: at ? at.z : dit() ? (free % 2 ? -1.3 : 1.3) : 0, w: .4, h: BAY.nw, d: BAY.nw, col: 1, under: y < 0});
        if (ok) { edges.push({a: src.name, b: p.name, stage: 1, str: .6}); lastOf[src.name] = p.name; }
      }
    }
    const nh = mm.kind === 'attn' ? (nHeads ?? (+st.structure?.model?.n_heads || 0)) : 0; let heads = null;
    if (nh) {                                                          // the heads: a ring round the stream (y-z plane)
      u += BAY.gap;
      let hb = .9, R = nh * hb * 1.7 / (2 * Math.PI);
      if (R > 5.2) { R = 5.2; hb = Math.max(.28, 2 * Math.PI * R / (nh * 1.7)); }
      R = Math.max(3.4, R); heads = {n: nh, R, hb};
      const every = Math.ceil(nh / 16);
      for (let h = 0; h < nh; h++) {
        const a = h / nh * Math.PI * 2 + Math.PI / 2, sy = Math.sin(a), sz = Math.cos(a), lr = R + hb / 2 + .45;
        add({key: `H${h}`, role: 'head', head: h, u, y: R * sy, z: R * sz, w: .5, h: hb, d: hb, col: 2, ly: lr * sy, lz: lr * sz, under: sy < -.3, labelled: h % every === 0});
      }
    }
    if (outs.length) u += BAY.gap;
    const so = fanSlots(outs.length - 1);
    outs.forEach((c, k) => add(k ? {key: c.name, c, role: 'out', u, y: so[k - 1][0] * 1.3, z: so[k - 1][1], w: BAY.th, h: BAY.pw, d: BAY.pw, col: 3, under: so[k - 1][0] < 0}
                                 : {key: c.name, c, role: 'out', u, y: 0, z: 0, w: BAY.th, h: BAY.ow, d: BAY.ow, col: 3, under: false}));   // the output: a plate the stream passes through
    const sinks = projs.map(c => lastOf[c.name]), out0 = outs[0]?.name ?? 'ring';
    if (heads) for (let h = 0; h < nh; h++) { for (const k of sinks) edges.push({a: k, b: `H${h}`, stage: 2, str: .09}); edges.push({a: `H${h}`, b: out0, stage: 3, str: .4, head: h}); }
    else for (const k of sinks) edges.push({a: k, b: out0, stage: 2, str: .6});
    for (const c of outs) edges.push({a: c.name, b: 'ring', stage: heads ? 4 : 3, str: .85});
    const rows = {};                                                   // parts side by side (q / k / v ...): every other name sits a step further out, so the labels never collide
    for (const n of nodes) if (n.c) (rows[`${n.u}|${n.y}`] ||= []).push(n);
    for (const g of Object.values(rows)) if (g.length > 1) g.sort((a, b) => a.z - b.z).forEach((n, i) => { n.lo = (i % 2) * 1.1; });
    if (dit()) for (const n of nodes) if (n.role === 'post' && n.under) n.lo = (n.lo || 0) + 1.2;      // q_norm / k_norm: names clear of their small plates
    return {nodes, edges, heads, W: u + BAY.th / 2 + BAY.padR + (outs.length ? 0 : 1.6), cols: 3, stages: heads ? 4 : 3, ...extent(nodes)};
  }
  function planMoE(mm) {
    const mi = mm.moe, E = Math.max(1, mi.num_experts | 0), uR = BAY.padL + 1, uE = uR + BAY.step + .6, nodes = [], edges = [];
    nodes.push({key: 'router', role: 'router', u: uR, y: 0, z: 0, w: BAY.th, h: 2.2, d: 2.2, col: 0, under: false});
    edges.push({a: 'tap', b: 'router', stage: 0, str: .9});
    let reach;
    if (E <= 16) {                                                     // a ring of experts round the stream
      const eb = E <= 8 ? 1.2 : .95, R = Math.max(3.2, E * eb * 1.75 / (2 * Math.PI));
      for (let e = 0; e < E; e++) {
        const a = e / E * Math.PI * 2 + Math.PI / 2, sy = Math.sin(a), sz = Math.cos(a), lr = R + eb / 2 + .45;
        nodes.push({key: `E${e}`, role: 'expert', expert: e, u: uE, y: R * sy, z: R * sz, w: BAY.th, h: eb, d: eb, col: 1, ly: lr * sy, lz: lr * sz, under: sy < -.3, labelled: true});
      }
      reach = R + eb / 2;
    } else {                                                           // many experts: a square grid in the y-z plane with a hole for the stream
      let n = Math.ceil(Math.sqrt(E)), c = 1.1, cells = [];
      for (;; n++) {
        c = Math.min(1.1, 11 / n); cells = [];
        for (let r = n - 1; r >= 0; r--) for (let q = 0; q < n; q++) { const y = (r - (n - 1) / 2) * c, z = (q - (n - 1) / 2) * c; if (Math.hypot(y, z) > 1.5 + c * .4) cells.push([y, z]); }
        if (cells.length >= E) break;
      }
      const eb = c * .78;
      for (let e = 0; e < E; e++) nodes.push({key: `E${e}`, role: 'expert', expert: e, u: uE, y: cells[e][0], z: cells[e][1], w: BAY.th, h: eb, d: eb, col: 1, under: false, labelled: false});
      reach = (n - 1) / 2 * c + eb / 2;
    }
    for (let e = 0; e < E; e++) edges.push({a: 'router', b: `E${e}`, stage: 1, expert: e, route: true}, {a: `E${e}`, b: 'ring', stage: 2, expert: e});
    if (mi.shared) {
      nodes.push({key: 'shared', role: 'shared', u: uE, y: reach + 2.2, z: 0, w: BAY.th, h: 1.4, d: 2.4, col: 1, under: false});
      edges.push({a: 'tap', b: 'shared', stage: 1, str: .6}, {a: 'shared', b: 'ring', stage: 2, str: .6});
    }
    return {moe: true, nodes, edges, W: uE + BAY.th / 2 + 3.4, cols: 1, stages: 2, ...extent(nodes)};
  }
  function makeLayout() {
    for (const k of Object.keys(layout)) delete layout[k];
    bay = null;
    const f = st.view.level === 'component' ? st.view.focus : null;
    let shift = 0;                                                   // room made by the opened block: everything after it moves right by this
    const lat = latentAt(); latentX = null;
    for (const l of layers()) {
      if (l.index === lat) { latentX = l.index * P + shift + LATENT / 2; shift += LATENT; }
      const mods = layerItems(l.modules || []), x0 = l.index * P + shift, adds = addPoints(mods, l.adds_after), gaps = mods.map((m, i) => adds.has(i) ? 1.3 : mods.length > 5 ? .8 : .5);
      const rings = [];
      const nat = mods.reduce((s, m, i) => s + (DIM[m.kind]?.w ?? 1) + gaps[i], 0), k = (P - 1.4) / nat;
      let x = x0 + 0.9, extra = 0; const out = {};
      mods.forEach((m, i) => {
        const w0 = (DIM[m.kind]?.w ?? 1) * k; let w = w0;
        if (f && f.layer === l.index && f.mod === m.name) {
          const plan = planBay(m);
          if (plan) { extra = Math.max(0, plan.W - w0); bay = {...plan, L: l.index, mod: m.name, s: x, extra}; w = w0 + extra; }
        }
        out[m.name] = {x0: x, x1: x + w, w0, kind: m.kind, m, dim: DIM[m.kind] ?? DIM.norm, ring: null};
        if (adds.has(i)) rings.push({i, x: x + w + gaps[i] * k * 0.5});
        x += w + gaps[i] * k;
      });
      mods.forEach((m, i) => { if (m.kind !== 'norm') out[m.name].ring = rings.find(r => r.i >= i)?.x ?? null; });   // where this part's output joins the stream (after its post norm, when there is one)
      layout[l.index] = {x0, x1: x0 + P + extra, mods: out, rings: rings.map(r => r.x)};
      shift += extra;
    }
  }

  const modOf = (L, kind) => Object.values(layout[L]?.mods || {}).find(m => m.kind === kind);
  /** World point of a site on layer L (column z offset zc). */
  function sitePoint(L, site, zc = 0) {
    if (isVisSite(site)) return new THREE.Vector3(site === 'proj_out' ? (visPts?.projX ?? VIS.projX) : visPts?.blocks[L] ?? VIS.endX, VIS.y, VIS.z);   // a vision block / the projector, never the language-model layer with that index
    const l = layout[L]; if (!l) return null;
    const ring = kind => { const m = modOf(L, kind); return m?.ring != null ? new THREE.Vector3(m.ring, STREAM.y, zc) : null; };
    const top = kind => { const m = modOf(L, kind); return m ? new THREE.Vector3((m.x0 + m.x1) / 2, STREAM.y + m.dim.h, zc) : null; };
    const mlp = modOf(L, 'mlp');
    return ({resid_pre: new THREE.Vector3(l.x0 + 0.4, STREAM.y, zc), resid_post: new THREE.Vector3(l.x1 - 0.4, STREAM.y, zc),
             attn_out: ring('attn'), cross_out: l.mods.attn2?.ring != null ? new THREE.Vector3(l.mods.attn2.ring, STREAM.y, zc) : null, mlp_out: ring('mlp'), mlp_in: mlp ? new THREE.Vector3(mlp.x0, STREAM.y + 1, zc) : null,
             attn_heads: top('attn'), mlp_neurons: top('mlp')})[site] ?? new THREE.Vector3((l.x0 + l.x1) / 2, STREAM.y, zc);
  }

  // ---------- builders
  let troughOff = false, modelOnly = [], trough = null, labels = [], pick = [], slabs = [], detail = [], ringMeshes = [], fibres = null, streamFlow = null, expertDots = null, routeInfo = [], routeTok = -1;
  const mat = (color, o = {}) => new THREE.MeshStandardMaterial({color, roughness: .62, metalness: .12, ...o});
  function box(cx, cy, cz, w, h, d, color, {oid, ghost, aria, tint: tintIn, glass = !ghost} = {}) {
    const g = new THREE.BoxGeometry(w, h, d), uvBase = g.attributes.uv.array.slice(); cellUV(g, w, h, d);
    const tint = tintIn ? new THREE.Color(tintIn) : glowOf(color);                       // outline + cell glow: a bright tint of the block's own colour
    const m = new THREE.Mesh(g, ghost ? mat(color, {transparent: true, opacity: .28, depthWrite: false})
      : mat(new THREE.Color(color).multiplyScalar(glass ? .5 : 1), {map: cellTexture(), emissive: tint.clone().multiplyScalar(.55), emissiveMap: glowTexture(), roughness: .35, metalness: .3,
          ...(glass ? {transparent: true, opacity: .62, depthWrite: false} : {})}));
    m.position.set(cx, cy + h / 2, cz);
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({color: tint.clone().multiplyScalar(ghost ? 1 : 1.15), transparent: !!ghost, opacity: ghost ? .4 : 1}));
    m.add(e); m.userData = {oid, uvBase, edges: e, aria, hl: ghost ? undefined : tint.clone().multiplyScalar(1.15)};
    if (glass) m.renderOrder = 1;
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
  // data lines above the model (trajectories, patch paths, logit lens): about 3x thicker in the model view, where the thin ones vanish
  const OVER_FAT = 3;
  let overThick = [];                     // tubes (with their two geometries) and dots whose size follows the level
  function overTube(points, color, r, opts) {
    const m = tube(points, color, r, opts), fat = tube(points, color, r * OVER_FAT, opts);
    m.geos = [m.geometry, fat.geometry]; world.remove(fat); fat.material.dispose(); overThick.push(m);
    return m;
  }
  function sizeOver(model) { for (const m of overThick) { if (m.geos) m.geometry = m.geos[model ? 1 : 0]; else m.scale.setScalar(model ? OVER_FAT : 1); } }
  // screen pixels between neighbouring language-model layers / vision blocks (the narrower end of the row, re-measured every frame): a row of
  // labels thins out (every k-th) until they no longer overlap, and fills in again when zoomed in; `every` is the least thinning (the old fixed rule)
  let pxLM = 99, pxVis = 99; const LAB_PX = 36;
  const labStep = (every, px) => Math.max(every, Math.ceil(LAB_PX / Math.max(px, 1)));
  function measurePitch(w, h) {
    const a = new THREE.Vector3(), b = new THREE.Vector3(), px = (x, z, dx) => { a.set(x, 0, z).project(camera); b.set(x + dx, 0, z).project(camera); return a.z < 1 && b.z < 1 ? Math.hypot((b.x - a.x) * w / 2, (b.y - a.y) * h / 2) : 99; };
    const n = nL(), nv = visBlocks(), zl = STREAM.z + 1.4, zv = VIS.z + VIS.d / 2 + 1.2;
    pxLM = n ? Math.min(px(0, zl, P), px(n * P, zl, P)) : 99;
    pxVis = nv ? Math.min(px(VIS.endX - (nv - 1) * VIS.pitch, zv, VIS.pitch), px(VIS.endX, zv, VIS.pitch)) : 99;
  }
  const arc = (a, b, lift) => { const mid = a.clone().lerp(b, .5); mid.y = Math.max(a.y, b.y) + lift; return [a, mid, b]; };
  /** DOM label at a world point. kind: 'btn' (focusable object), 'txt'; when(level) decides visibility. under: hangs below the point.
   *  prio: takes part in the screen-space dodge (0 = always placed, then 1, 2 ...; a label that finds no free spot hides, its box keeps the tooltip)
   *  over: world segments [a, b] (the top edges of a row) the whole width of the label stays above
   *  clamp: the label is kept inside the stage (a wide title near the edge slides in instead of being cut off) */
  function label(p, text, {oid, cls = '', aria, when = () => true, dy = 0, x, under = false, prio, clamp = false, ks, over, end} = {}) {
    const node = document.createElement(oid ? 'button' : 'span');
    node.className = `sl ${cls}`; node.textContent = text; node.hidden = true;
    if (oid) { node.dataset.oid = oid; node.tabIndex = -1; node.setAttribute('aria-label', aria || text); node.title = aria || text; }
    labelsEl.appendChild(node);
    labels.push({node, p, when, dy, x: x ?? p.x, under, prio, clamp, ks, over, end});
    return node;
  }
  function ring(x, zc, ghost) {
    const t = new THREE.Mesh(new THREE.TorusGeometry(1.7, .1, 8, 40), new THREE.MeshBasicMaterial({color: new THREE.Color('#f3f0ea').multiplyScalar(1.5), transparent: !!ghost, opacity: ghost ? .4 : 1}));      // the add node: the sub-layer's output joins the stream here
    t.rotation.y = Math.PI / 2; t.position.set(x, STREAM.y + .05, zc); world.add(t);
    return t;
  }

  /** One full architecture (main, or a ghost column for another model/condition). */
  function buildArch(zc, ghost, name) {
    const n = nL(), x0 = -7, x1 = xEnd() + 8;
    // the stream's floor under a text model's blocks (a measured tube replaces it); on an image transformer it was a bare slab with nothing to say
    const tb = dit() ? null : box((x0 + x1) / 2, 0, zc, x1 - x0, .7, STREAM.z * 2, C.stream, {ghost}); if (!ghost) trough = tb;
    const s = st.structure;
    const file = isFile();                                            // a view-only file has no embedding, final norm or output head
    const embedName = dit() ? s.embed?.name ?? 'img_in' : 'embed_tokens', headName = dit() ? s.unembed?.name ?? 'proj_out' : 'lm_head';
    if (!file) {
    box(-4, STREAM.y - 1.2, zc, 3.6, 2.4, 5, C.io, {oid: ghost ? null : 'embed', ghost, aria: `${embedName} ${shape(s.embed?.params?.weight)}`});
    box(xEnd() + 1, STREAM.y - .75, zc, .7, 1.5, 2.6, C.norm, {oid: ghost ? null : 'final_norm', ghost, aria: 'final norm'});
    box(xEnd() + 4.5, STREAM.y - 1.2, zc, 3.6, 2.4, 5, C.io, {oid: ghost ? null : 'unembed', ghost, aria: `${headName} ${shape(s.unembed?.params?.weight)}`});
    }
    if (ghost) {
      label(new THREE.Vector3(-6, STREAM.y + 3.5, zc), name, {cls: 'ghost-lbl'});
      for (const l of layers()) {                                     // same shapes as the main column (layer slab, plates, norm collars), faded
        const lay = layout[l.index], moe = l.modules.some(m => m.moe), base = new THREE.Color(moe ? '#f2a6c8' : '#9fd27a');
        box((lay.x0 + lay.x1) / 2, 0, zc, SLAB.w, SLAB.h, SLAB.d, base.clone().multiplyScalar(.5), {ghost: true, tint: base.clone().lerp(new THREE.Color('#ffffff'), .15)});
        for (const m of Object.values(lay.mods)) {
          if (m.kind === 'attn' || m.kind === 'mlp') box((m.x0 + m.x1) / 2, STREAM.y - m.dim.h, zc, .5, m.dim.h * 2, m.dim.d * 2.2, new THREE.Color(C[m.kind]).multiplyScalar(.9), {ghost: true, tint: new THREE.Color(C[m.kind]).multiplyScalar(1.3)});
          else box((m.x0 + m.x1) / 2, STREAM.y - 1.3, zc, m.x1 - m.x0, 2.6, 3.4, C[m.kind] || C.norm, {ghost: true});
        }
        for (const x of lay.rings) ring(x, zc, true);
      }
      return;
    }
    const lv = () => st.view.level !== 'model';
    if (!file) {
    label(new THREE.Vector3(-4, STREAM.y + 2.4, 0), embedName, {oid: 'embed', aria: `${embedName} ${shape(s.embed?.params?.weight)}`, cls: 'mod', when: lv});
    label(new THREE.Vector3(xEnd() + 4.5, STREAM.y + 2.4, 0), s.tied_embeddings ? 'lm_head · tied' : headName, {oid: 'unembed', aria: `${headName} ${shape(s.unembed?.params?.weight)}${s.tied_embeddings ? ', tied with embed_tokens' : ''}`, cls: 'mod', when: lv});
    }
    if (latentX != null) {                                            // the latent between a VAE's two runs, and the name of each run
      const m = box(latentX, STREAM.y - 2.2, 0, 2.2, 4.4, 4.4, '#6a5420', {aria: 'latent: the encoder ends here, the decoder starts'}); m.userData.edges.material.color.set('#ffd27a');
      label(new THREE.Vector3(latentX, SLAB.h + 4, 0), 'latent', {cls: 'mf-run latent'});
      const lat = latentAt(), mid = (a, b) => (layout[a].x0 + layout[b].x1) / 2;
      label(new THREE.Vector3(mid(0, lat - 1), SLAB.h + 4, 0), 'encoder', {cls: 'mf-run'});
      label(new THREE.Vector3(mid(lat, n - 1), SLAB.h + 4, 0), 'decoder', {cls: 'mf-run'});
    }
    const every = Math.ceil(n / 10), wide = file ? Math.max(3, ...layers().map(l => blockTag(l.index).length)) / 3 : 1;
    for (const l of layers()) {
      const L = l.index, lay = layout[L];
      const own = dit() && st.view.level === 'component' && bay?.L === L;       // the opened block of an image transformer: under its title
      label(new THREE.Vector3((lay.x0 + lay.x1) / 2, own ? STREAM.y - bay.lo - (innerWidth < 700 ? 10 : 6.5) : 0, STREAM.z + 1.4), Ln(L), {prio: dit() && !own ? 2 : undefined, ks: dit() ? [0] : undefined, oid: `resid:${L}`, aria: `${Ln(L)}${file ? '' : ' residual stream'} (${l.modules.map(m => m.name).join(', ')})${edits[L] ? (edits[L].cls === 'mixed' ? ', mixed edits' : ', edited') : ''}`, cls: `lay${edits[L] ? ` cl-${edits[L].cls}${edits[L].off ? ' off' : ''}` : ''}`,
        when: lvl => lvl !== 'model' || L % labStep(every, pxLM / wide) === 0 || edits[L]});
      const moe = l.modules.some(m => m.moe), ed = edits[L];
      const base = ed && !ed.off ? C[ed.cls] : moe ? '#f2a6c8' : '#9fd27a';
      const slab = box((lay.x0 + lay.x1) / 2, 0, 0, SLAB.w, SLAB.h, SLAB.d, new THREE.Color(base).multiplyScalar(.22), {glass: true, tint: new THREE.Color(base).lerp(new THREE.Color('#ffffff'), .15),
        oid: `resid:${L}`, aria: `${Ln(L)}${moe ? ' · mixture of experts' : ''}${ed ? ' · edited' : ''}: ${l.modules.map(m => m.name).join(', ')}`});
      if (ed) { slab.userData.hl = new THREE.Color(C[ed.cls]).multiplyScalar(1.6); slab.userData.edges.material.color.copy(slab.userData.hl); }
      slabs.push(slab);
      const kids0 = world.children.length;
      if (st.view.level !== 'component') {             // layer view: a bracket under this layer's own plates, and its label on the bracket (seen from the side, a floor label drifts under the neighbour)
        const a = lay.x0 + .4, b = lay.x1 - .4, y = 3.6, z = 4, g = new THREE.BufferGeometry().setFromPoints([[a, y + .9], [a, y], [b, y], [b, y + .9]].map(([px, py]) => new THREE.Vector3(px, py, z)));
        const br = new THREE.Line(g, new THREE.LineBasicMaterial({color: new THREE.Color(C.mixed)})); world.add(br); brackets[L] = br;
        labels[labels.length - 1].near = new THREE.Vector3((a + b) / 2, y, z);
      }
      for (const m of Object.values(lay.mods)) {
        const oid = `mod:${L}:${m.m.name}`, aria = file ? `${Ln(L)} ${groupName(m.m.name)}: ${(m.m.children || []).map(c => inGroup(c.name, m.m.name)).join(', ')}` : m.kind === 'group' ? `L${L} per-layer input (${m.m.children.map(c => c.name).join(' → ')}): click to open` : `L${L} ${m.m.name} ${m.m.type}`;
        const opened = bay?.L === L && bay.mod === m.m.name;          // its plate is replaced by its parts (buildChildren); a module with nothing to unfold keeps its plate
        if (opened) { /* the bay */ } else if (PLATE.has(m.kind)) box((m.x0 + m.x1) / 2, STREAM.y - m.dim.h, 0, .5, m.dim.h * 2, m.dim.d * 2.2, new THREE.Color(C[m.kind]).multiplyScalar(.4), {oid, aria, glass: true, tint: new THREE.Color(C[m.kind]).multiplyScalar(1.3)});   // a plate the stream passes through
        else if (m.kind === 'group') box((m.x0 + m.x1) / 2, STREAM.y - m.dim.h, 0, m.x1 - m.x0, m.dim.h * 2, m.dim.d, C.group, {oid, aria, glass: true, tint: new THREE.Color(C.group).multiplyScalar(2.2)});   // the abstract box of a side branch
        else box((m.x0 + m.x1) / 2, STREAM.y - 1.3, 0, m.x1 - m.x0, 2.6, 3.4, C[m.kind] || C.norm, {oid, aria});                                              // a norm: a collar round the stream
        if (opened) continue;
        const cx = (m.x0 + m.x1) / 2;
        if (m.kind === 'norm') label(new THREE.Vector3(cx, STREAM.y - 3, 0), normName(m.m.name), {oid, aria, cls: 'norm', under: true, prio: 3, ks: [0, 1],          // norms are secondary: under the stream, shown only where there is room (hover names them too)
          when: lvl => lvl === 'component' ? st.view.focus?.layer === L : lvl === 'layer' && spanOf() <= 3 && L >= st.view.first && L < st.view.first + spanOf()});
        else label(new THREE.Vector3(cx, STREAM.y + m.dim.h, 0), m.m.name === PLE ? 'per-layer input' : file ? groupName(m.m.name) : m.m.name,
          {oid, aria, cls: 'mod', prio: 1, when: lvl => lvl === 'component' ? st.view.focus?.layer === L : lvl === 'layer' && spanOf() <= 4});
      }
      for (const x of lay.rings) { const rg = ring(x, 0); rg.userData.ringL = L; ringMeshes.push(rg); }
      for (let i = kids0; i < world.children.length; i++) detail.push(world.children[i]);
    }
  }

  // ---------- vision-language models: the vision encoder's blocks (a smaller stack behind the language model), the projector, the image
  // image -> V0 ... Vn-1 -> projector -> a link into the embedding of the language model. Text-only models have no st.structure.vision: nothing is drawn.
  let visBox = null, visImg = {name: null, el: null, loading: null}, visPts = null, visLink = null;   // visPts: {blocks: x of each block, y, z, projX} and visLink: the curve of the projector -> LM tube, for anchors and the image-pass glow
  const visBlocks = () => st.structure?.vision?.n_layers || 0;
  const visX0 = () => VIS.endX - (visBlocks() - 1) * VIS.pitch - 11;      // left edge of the column (the image stands there)
  function loadVisImage(name) {                                            // the processed image as the encoder sees it: fetched once per image, then drawn as a plane
    if (visImg.loading === name) return;
    visImg.loading = name;
    const im = new Image();
    im.onload = () => { if (visImg.loading === name) { visImg = {name, el: im, loading: null}; build(); } };
    im.onerror = () => { if (visImg.loading === name) { visImg = {name, el: null, loading: null}; } };
    const [nm, ver] = [name.slice(0, name.lastIndexOf('#')), name.slice(name.lastIndexOf('#') + 1)];
    im.src = '/api/model/image?_=' + encodeURIComponent(nm) + '&v=' + encodeURIComponent(ver);
  }
  // ---------- a vision tool's per-patch result (data.patch_grid) painted over the image plane
  // visHeat = {grid: the tool's patch_grid, tool, run_id, hidden, canvas}; cleared when the image changes. Text-only models never draw it.
  let visHeat = null, heatBox = null, imgBox = null, imgGeo = null;      // imgGeo: where the picture plane stands: left x, top y, width, height, z
  // per-block marks of the last result (cleared by the next result / a model change): visRew = {vals: {block: rewrite}, max} from vision_layers, visFocus = a block index | 'proj' the result is about,
  // visPatch = {r0, c0, r1, c1, until, mesh}: a patch block outlined on the picture (event wb:showpatch)
  let visRew = null, visFocus = null, visPatch = null, visPatchT = 0;
  const HEAT_SEQ = ['#16324a', VIS_COLOR, '#ffe08a'], HEAT_NEG = '#338ced', HEAT_POS = '#e76624';      // sequential: deep blue -> the vision colour -> pale gold; diverging: blue - clear - orange
  const heatSpan = g => { const v = g.values.flat().filter(Number.isFinite); const lo = Number.isFinite(g.vmin) ? g.vmin : Math.min(...v), hi = Number.isFinite(g.vmax) ? g.vmax : Math.max(...v); return g.diverging ? {lo: -Math.max(Math.abs(lo), Math.abs(hi), 1e-9), hi: Math.max(Math.abs(lo), Math.abs(hi), 1e-9)} : {lo, hi: hi > lo ? hi : lo + 1e-9}; };
  function heatColor(g, span, x) {        // -> [r, g, b, a] (0..255); alpha carries the "semi-transparent"
    if (!Number.isFinite(x)) return [0, 0, 0, 0];
    const c = new THREE.Color();
    if (g.diverging) {
      const t = Math.max(-1, Math.min(1, x / span.hi));
      c.set(t < 0 ? HEAT_NEG : HEAT_POS); return [c.r * 255, c.g * 255, c.b * 255, 235 * Math.abs(t) ** .8];
    }
    const t = Math.max(0, Math.min(1, (x - span.lo) / (span.hi - span.lo))), k = t < .5 ? 0 : 1;
    c.set(HEAT_SEQ[k]).lerp(new THREE.Color(HEAT_SEQ[k + 1]), t * 2 - k);
    return [c.r * 255, c.g * 255, c.b * 255, 90 + 150 * t];
  }
  function paintHeat(g) {
    const R = g.rows, C = g.cols, px = Math.max(6, Math.min(24, Math.floor(512 / Math.max(R, C)))), span = heatSpan(g);
    const cv = document.createElement('canvas'); cv.width = C * px; cv.height = R * px; const cx = cv.getContext('2d');
    for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) { const [r, gg, b, a] = heatColor(g, span, g.values[i][j]); cx.fillStyle = `rgba(${r | 0},${gg | 0},${b | 0},${(a / 255).toFixed(3)})`; cx.fillRect(j * px, i * px, px, px); }
    return cv;
  }
  const heatPanel = document.createElement('div');          // legend + label + hide toggle, shown only while a result is on the image
  heatPanel.className = 'sc-vheat'; heatPanel.hidden = true;
  heatPanel.style.cssText = 'position:absolute;right:var(--sp-3);bottom:26px;z-index:2;max-width:300px;padding:6px 8px;font-size:var(--fs-s);color:var(--text-2);background:rgba(14,14,13,.78);backdrop-filter:blur(12px);border-radius:var(--r-m);flex-direction:column;gap:4px';
  el.appendChild(heatPanel);
  function heatUI() {
    const g = visHeat?.grid;
    heatPanel.hidden = !g || !visBlocks();
    heatPanel.style.display = heatPanel.hidden ? 'none' : 'flex';
    if (heatPanel.hidden) return;
    const span = heatSpan(g), fmt = x => Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 1 ? x.toFixed(2) : x.toPrecision(2);
    const bar = g.diverging ? `linear-gradient(90deg, ${HEAT_NEG}, rgba(255,255,255,.12), ${HEAT_POS})` : `linear-gradient(90deg, ${HEAT_SEQ.join(', ')})`;
    heatPanel.innerHTML = `<div style="display:flex;gap:6px;align-items:center"><b style="flex:1">on the image · ${visHeat.tool}</b><button type="button" class="vheat-z" title="fly the camera to a close-up of the picture" style="cursor:pointer">zoom to image</button><button type="button" class="vheat-t" aria-pressed="${!visHeat.hidden}" title="show / hide the heatmap on the image plane" style="cursor:pointer">${visHeat.hidden ? 'show' : 'hide'}</button></div>` +
      `<div style="max-height:4.6em;overflow:hidden" title="${esc2(g.label || '')}">${esc2(short(g.label || '', 120))}</div>` +
      `<div style="height:8px;border-radius:4px;background:${bar}"></div><div style="display:flex;justify-content:space-between" class="num"><span>${fmt(span.lo)}</span><span>${fmt(span.hi)}</span></div>` +
      `<div class="faint" data-vheat-hover>${HEAT_HINT}</div>`;
    heatPanel.querySelector('.vheat-t').onclick = () => { visHeat.hidden = !visHeat.hidden; heatUI(); build(); };
    heatPanel.querySelector('.vheat-z').onclick = () => { if (!flyToImage()) toast('the picture is not drawn yet', 'info'); };
  }
  const HEAT_HINT = 'hover the image: <i>img r,c</i> · value · click: copy token position';
  const esc2 = s => String(s).replace(/[&<>"]/g, ch => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[ch]));
  let heatHoverOn = false;                 // t = a readout, null = back to the hint (the pointer left the picture, or a new result came)
  const heatHover = t => {
    const n = heatPanel.querySelector('[data-vheat-hover]'); if (!n) return;
    if (t) { n.textContent = t; heatHoverOn = true; } else if (heatHoverOn) { n.innerHTML = HEAT_HINT; heatHoverOn = false; }
  };
  const flyToImage = () => { if (!imgBox || !visBlocks()) return false; frameBox(imgBox, IMG_DIR.clone()); return true; };
  // vision_layers: per block 1 - cos (the table's rows "block N", or data.blocks / data.rewrite when the tool sends them) -> {vals: {block: rewrite}, max}
  function rewriteOf(res) {
    const vals = {}, d = res?.data, put = (b, v) => { b = +b; v = +v; if (Number.isInteger(b) && b >= 0 && Number.isFinite(v) && v >= 0) vals[b] = v; };
    if (Array.isArray(d?.blocks)) d.blocks.forEach((r, i) => put(r.block ?? r.index ?? r.layer ?? i, r.rewrite ?? r.rew));
    else if (Array.isArray(d?.rewrite)) { const o = d.rewrite.length > visBlocks() && d.rewrite[0] == null ? 1 : 0; d.rewrite.forEach((v, i) => { if (v != null && i >= o) put(i - o, v); }); }
    else for (const r of res?.table?.rows || []) { const m = /^block (\d+)$/.exec(String(r[0])); if (m && r[2] !== '' && r[2] != null) put(m[1], r[2]); }
    const ks = Object.keys(vals); if (!ks.length) return null;
    return {vals, max: Math.max(...ks.map(k => vals[k]), 1e-9)};
  }
  // which vision block ('proj' = the projector) a result is about: a vis_* site + layer (patch_activations, collect_activations ...) or a coder on one
  function visTargetOf(res, inputs) {
    const d = res?.data || {}, n = visBlocks(), site = d.site ?? inputs?.site, lay = d.layer ?? inputs?.layer;
    if (isVisSite(site)) { if (site === 'proj_out') return 'proj'; let L = Number(lay); if (!Number.isFinite(L)) return null; if (L < 0) L += n; return L >= 0 && L < n ? L : null; }
    const aid = Number(inputs?.sae ?? inputs?.transcoder ?? inputs?.vae ?? inputs?.coder ?? inputs?.crosscoder), a = Number.isFinite(aid) ? artById(aid) : null, src = a ? sourcesOf(a) : [];
    if (src.length && src.every(x => x.vis)) return src[0].site === 'proj_out' ? 'proj' : src[0].layer;
    return null;
  }
  function clearVisPatch() { clearTimeout(visPatchT); if (visPatch?.mesh) { world.remove(visPatch.mesh); dispose(visPatch.mesh); } visPatch = null; }
  window.addEventListener('wb:toolresult', ev => {
    const {tool, res, inputs} = ev.detail || {}, g = res?.data?.patch_grid;
    tip.hidden = true; heatHover(null);                                  // a stale readout / tooltip of the previous result goes
    const grid = g && Array.isArray(g.values) && g.rows && g.cols ? g : null;
    const rew = tool === 'vision_layers' ? rewriteOf(res) : null, foc = visTargetOf(res, inputs);
    const marks = !!(visRew || visFocus != null || rew || foc != null);
    visRew = rew; visFocus = foc; clearVisPatch();
    if (!grid && !marks) return;
    if (grid) { visHeat = {grid, tool, run_id: res.run_id ?? null, hidden: false, canvas: paintHeat(grid)}; heatUI(); }
    if (!visBlocks()) return;
    build();
    if (grid && imgBox) autoFly(flyToImage);                              // shown on the image: close-up of the picture
    else if ((rew || foc != null) && visBox) autoFly(() => frameBox(visBox));
  });
  // a result table row asks for a patch block: outline it on the picture for a few seconds and fly there ({r0, c0, r1, c1} inclusive, in the image's patch grid)
  window.addEventListener('wb:showpatch', ev => {
    const q = ev.detail || {}, r0 = +q.r0, c0 = +q.c0; if (![r0, c0].every(Number.isFinite) || !visBlocks()) return;
    clearVisPatch();
    visPatch = {r0, c0, r1: Number.isFinite(+q.r1) ? +q.r1 : r0, c1: Number.isFinite(+q.c1) ? +q.c1 : c0, rows: +q.rows || 0, cols: +q.cols || 0};
    build(); flyToImage();
    const mine = visPatch; visPatchT = setTimeout(() => { if (visPatch === mine) { clearVisPatch(); requestRender(); } }, 7000);
  });
  /** what the pointer is over on the heat plane: {r, c, v, token} from the ray's uv hit, or null */
  function heatAt(o) {
    const g = visHeat?.grid, ip = g && o?.userData.heat ? ray.intersectObject(o, false)[0] : null;
    if (!ip?.uv) return null;
    const c = Math.min(g.cols - 1, Math.floor(ip.uv.x * g.cols)), r = Math.min(g.rows - 1, Math.floor((1 - ip.uv.y) * g.rows));
    return {r, c, v: g.values[r][c], token: Number.isFinite(g.pos0) ? g.pos0 + r * g.cols + c : null};
  }

  // an opened vision block: the same unfold as a language-model layer. Its modules sit in a row along the stream (norm collars, the attention bay with
  // its ring of heads, the MLP bay); what lies before it slides aside; the stream tube runs through all of it. visShift: {o|p, x} = final x of what moves.
  let visOpenK = null, visShift = [], visE = 0, visER = 0, visOpenBox = null;     // visE: how far what lies before the opened block slides left; visER: how far what lies after it (and the projector) slides right
  const visHeads = v => {                                              // heads of the vision config (the server's field when it sends one, else read off the width)
    const n = +(v.n_heads ?? v.num_attention_heads ?? v.heads); if (n > 0) return n;
    for (const hd of [72, 64, 80, 96, 128, 48, 32]) if (v.d % hd === 0 && v.d / hd >= 4) return v.d / hd;
    return 12;
  };
  // the same two steps as the language model's layer -> component views: first the block opens into its abstract parts (norm, attention, norm, MLP: plates and
  // collars along the stream); then clicking attention / MLP opens that one into its real parts (the bay of planBay). visSub = the name of the module opened, or null.
  let visSub = null, visE0 = 0, visER0 = 0, visBay = null;
  const visModule = name => (st.structure?.vision?.modules || []).find(m => m.name === name);
  const visCanOpen = name => { const m = visModule(name); return !!m && (m.kind === 'attn' || m.kind === 'mlp') && !!planBay(m, visHeads(st.structure.vision)); };
  let compOpenAt = -1e9;                // the same for an attention / MLP block opened by the first press
  let visOpenAt = -1e9;                 // when a vision block / part last opened: the second press of a double-click cancels the fly-to it started, so dblclick frames it again
  function setVisOpen(k, sub = null) {
    if (k != null && !(k >= 0 && k < visBlocks())) k = null;
    if (k == null || !visCanOpen(sub)) sub = null;
    if (k === visOpenK && sub === visSub && k != null) return;
    const same = k != null && k === visOpenK, up = same && visSub != null && sub == null;     // up: the module folds back to the abstract view (as component -> layer)
    const go = keep => { visE0 = keep ? visE : 0; visER0 = keep ? visER : 0; visOpenK = k; visSub = sub; visOpenAt = performance.now(); build(); const bx = k != null ? visOpenBox : visBox; if (bx) frameBox(bx, k != null ? DIRC.clone() : null); };
    if (visOpenK != null && (!same || up)) closeThen(() => go(false)); else go(same);
  }
  function visClick(pp) {                                              // a click on vision part pp = parseId(oid): the block toggles; attention / MLP of the open block step in / out
    if (!pp.path) return setVisOpen(visOpenK === pp.vl ? null : pp.vl);
    if (pp.path.includes('.') || !visCanOpen(pp.path)) return;
    setVisOpen(pp.vl, visOpenK === pp.vl && visSub === pp.path ? null : pp.path);
  }
  function planVis(v, sub) {                    // the modules in the order given (execution order), with a "+" ring after each one named by adds_after
    const parts = [], nh = visHeads(v), mods = v.modules || [], adds = addPoints(mods, v.adds_after); let total = 1.2;
    mods.forEach((m, i) => {
      const block = m.kind === 'attn' || m.kind === 'mlp', pb = block && m.name === sub ? planBay(m, nh) : null;
      const w = pb ? pb.W : block ? 1 : .8, gap = adds.has(i) ? 2 : pb ? 1.4 : 1.6;
      parts.push({m, pb, plate: block && !pb, collar: !block, x: total, w, ring: adds.has(i) ? total + w + gap / 2 : null});
      total += w + gap;
    });
    return {parts, nh, sub, total: total + .4};
  }
  function buildVisBlock(K, v, plan, slotL, z, vy) {
    const V = (x, y, zz) => new THREE.Vector3(x, y, zz), first = world.children.length, flow = [], bits = [], sub = plan.sub;
    const ve = visEdits[K]?.hl || {}, mark = (b, ...keys) => { markBox(b, pickCls(keys.map(k => ve[k]).find(Boolean))); return b; };
    const mid = V(slotL + plan.total / 2, vy, z), grow = b => { if (!sub) openNodes.push({mesh: b, from: mid, to: b.position.clone(), col: 0}); return b; };   // the abstract parts grow out of the middle of the block
    let bayFrom = -1, bayTo = -1;
    for (const pt of plan.parts) {
      const s0 = slotL + pt.x, m = pt.m, oid = `vis:${K}:${m.name}`, aria = `vision block ${K} ${m.name} ${m.type}`;
      if (pt.collar) {                                                 // a norm: a collar round the stream
        const cx = s0 + pt.w / 2;
        grow(mark(box(cx, vy - 1.3, z, pt.w, 2.6, 3.4, C.norm, {oid, aria}), m.name));
        label(V(cx, vy - 3, z), normName(m.name), {oid, aria, cls: 'norm', under: true, prio: 3, ks: [0, 1, 2], when: openAt});
        continue;
      }
      const tint = new THREE.Color(C[m.kind] || C.attn);
      if (pt.plate) {                                                  // not opened (or nothing to unfold): the plate the stream passes through; click it to open it
        const cx = s0 + .5, dm = DIM[m.kind] ?? DIM.attn, can = visCanOpen(m.name), pa = can ? `${aria}: click to open` : aria;
        grow(mark(box(cx, vy - dm.h, z, .5, dm.h * 2, dm.d * 2.2, tint.clone().multiplyScalar(.4), {oid, aria: pa, glass: true, tint: tint.clone().multiplyScalar(1.3)}), m.name));
        label(V(cx, vy + dm.h, z), m.name, {oid, aria: pa, cls: 'mod', prio: 1, when: openAt});
        continue;
      }
      bayFrom = world.children.length;
      const pb = pt.pb, joins = plan.parts.slice(plan.parts.indexOf(pt)).find(p => p.ring != null)?.ring;
      const at = {tap: V(s0 + BAY.tap, vy, z), ring: V(joins != null ? slotL + joins : s0 + pb.W + .6, vy, z)}, ft = tint.clone().multiplyScalar(1.6);
      for (const nd of pb.nodes) at[nd.key] = V(s0 + nd.u, vy + nd.y, z + nd.z);
      const qp = pb.nodes.find(n => n.role === 'proj' && /q_proj$|qkv|query/.test(n.key))?.key ?? pb.nodes.find(n => n.role === 'proj')?.key ?? `${m.name}.q_proj`;
      const from = V(s0 + pb.W / 2, vy, z);
      for (const nd of pb.nodes) {
        const p = at[nd.key], head = nd.role === 'head', c = nd.c;
        const poid = head ? `vis:${K}:${qp}` : `vis:${K}:${c.name}`, paria = head ? `vision block ${K} attention head ${nd.head}` : `vision block ${K} ${c.name} ${c.type} ${shape(c.params?.[weightKey(c)])}`;
        const b = box(p.x, p.y - nd.h / 2, p.z, nd.w, nd.h, nd.d, head ? C.attn : (c.kind === 'proj' || nd.role === 'out' ? (C[m.kind] || C.attn) : C.norm), {oid: poid, aria: paria});
        if (head) { b.userData.vhead = nd.head; mark(b, `head:${nd.head}`); } else mark(b, c.name);
        openNodes.push({mesh: b, from, to: b.position.clone(), col: nd.col});
        if (head && !nd.labelled) continue;
        const lp = nd.ly != null ? V(s0 + nd.u, vy + nd.ly, z + nd.lz) : V(s0 + nd.u, vy + nd.y + (nd.under ? -(nd.h / 2 + .3 + (nd.lo || 0)) : nd.h / 2 + .3 + (nd.lo || 0)), z + nd.z);
        const ln = label(lp, head ? `H${nd.head}` : leaf(c), {oid: poid, aria: paria, cls: nd.under ? 'child' : 'mod child', when: openAt, under: nd.under, prio: head || nd.role === 'expert' ? 2 : 1});
        if (head) ln.dataset.head = nd.head;
      }
      for (const e of pb.edges) { const a = at[e.a], b2 = at[e.b]; if (a && b2) flow.push({a, b: b2, str: e.str ?? .5, col: ft, stage: e.stage}); }
      label(V(s0 + pb.W / 2, vy - pb.lo - .3, z), `V${K} · ${m.name} opened${pb.heads ? ` · ${pb.heads.n} heads` : ''} · click a part for its weights`, {oid, aria: `vision block ${K} ${m.name} (the whole block)`, cls: 'wire', when: openAt, under: true, prio: 0});
      bits.push(pb); visBay = pb; bayTo = world.children.length;
    }
    for (const pt of plan.parts) if (pt.ring != null) { const rg = ring(slotL + pt.ring, z); rg.position.y = vy + .05; }
    const bb = new THREE.Box3(); for (let i = bayFrom >= 0 ? bayFrom : first; i < (bayFrom >= 0 ? bayTo : world.children.length); i++) bb.expandByObject(world.children[i]);   // framed: the whole block, or the one opened module
    visOpenBox = bb.isEmpty() ? null : bb.expandByScalar(1);
    if (flow.length) { const n0 = detail.length; flowMesh(flow, .16); detail.length = n0; }          // (flowMesh files its strands under "detail", which model view hides; these stay)
    legendShow.push(sub ? `vision block ${K} · ${sub} opened: stream → ${bits[0]?.heads ? `q / k / v projections → the ${plan.nh} heads → out_proj` : 'fc1 → activation → fc2'} → back into the stream · click a part for its weights, click ${sub} again or press Esc to fold it back`
      : `vision block ${K} opened: ${plan.parts.flatMap(p => [p.m.kind === 'attn' ? 'attention' : p.m.kind === 'mlp' ? 'MLP' : 'norm', ...(p.ring != null ? ['+'] : [])]).join(' → ')} along the stream ("+" ring = added back to the residual); click attention or MLP to open it into its parts · click the block again or press Esc to close`);
  }

  const rewCol = t => { t = Math.max(0, Math.min(1, t)); const k = t < .5 ? 0 : 1; return new THREE.Color(HEAT_SEQ[k]).lerp(new THREE.Color(HEAT_SEQ[k + 1]), t * 2 - k); };
  function tintSlab(b, t) {                                           // t 0..1: how much the block rewrites; glass colour, glow and outline follow the same ramp as the heatmap
    const c = rewCol(t);
    b.material.color.copy(c).multiplyScalar(.25 + .45 * t); b.material.emissive.copy(c).multiplyScalar(.2 + .6 * t); b.material.opacity = Math.max(b.material.opacity, .62 + .3 * t);
    b.userData.hl = c.clone().multiplyScalar(1.15); b.userData.edges.material.color.copy(b.userData.hl);
  }
  function lightBlock(b) {                                            // a vision block / the projector a result is about: accent glow + outline (as a language-model layer's edit marks)
    const c = new THREE.Color(C.accent);
    b.material.color.copy(c).multiplyScalar(.45); b.material.emissive.copy(c).multiplyScalar(.8); b.material.opacity = Math.max(b.material.opacity, .85);
    b.userData.hl = c.clone().multiplyScalar(2); b.userData.edges.material.color.copy(b.userData.hl);
  }

  function buildVision() {
    visBox = null; heatBox = null; imgBox = null; imgGeo = null; visOpenBox = null; visShift = []; visE = 0; visER = 0; visBay = null; visPts = null; visLink = null;
    const v = st.structure?.vision, n = v?.n_layers | 0; if (!n) { visOpenK = null; visSub = null; return; }
    if (visOpenK != null && visOpenK >= n) visOpenK = null;
    if (visOpenK == null || !visCanOpen(visSub)) visSub = null;
    const z = VIS.z, vy = VIS.y, x0 = visX0(), build0 = world.children.length, K = visOpenK;
    const lo = new THREE.Color(VIS_COLOR), ctr = i => VIS.endX - (n - 1 - i) * VIS.pitch;
    const plan = K != null ? planVis(v, visSub) : null;
    // the opened block gets its whole width plus a margin on both sides: what lies before it slides left by E, what lies after it (and the projector) right by ER
    const E = plan ? Math.max(0, plan.total + 2.5 - VIS.pitch * 1.5 + .3) : 0, ER = plan ? 3.4 : 0, PX = VIS.projX + ER; visE = E; visER = ER;
    const slotR = K != null ? ctr(K) + VIS.pitch / 2 : 0, slotL = plan ? slotR - Math.max(plan.total, VIS.pitch) : 0;
    visPts = {blocks: Array.from({length: n}, (_, i) => i === K ? slotL + plan.total / 2 : ctr(i) - (K != null && i < K ? E : 0) + (K != null && i > K ? ER : 0)), y: vy, z, projX: PX};
    const early = (o, x = o.position.x) => { if (E > 0) visShift.push({o, x}); return o; };          // moves aside with the blocks before the opened one
    const earlyLabel = () => { const l = labels[labels.length - 1]; if (E > 0) visShift.push({p: l.p, x: l.p.x}); };
    const late = (o, x = o.position.x) => { if (ER > 0) visShift.push({o, x, r: true}); return o; };            // moves aside with the blocks after the opened one
    const lateLabel = () => { const l = labels[labels.length - 1]; if (ER > 0) visShift.push({p: l.p, x: l.p.x, r: true}); };
    // the vision stream: a thin blue tube through the blocks, like the language model's residual stream (it runs on through an opened block)
    const tx0 = x0 + 7.6 - E, tx1 = PX - 1.2;
    tube([new THREE.Vector3(tx0, vy, z), new THREE.Vector3(tx1, vy, z)], lo.clone().multiplyScalar(1.15), .3, {opacity: .8});
    const every = Math.ceil(n / 9);
    label(new THREE.Vector3(ctr(0) - E + (VIS.endX - ctr(0)) * .25, vy + VIS.h * .5 + 5, z), `vision encoder · ${v.type} · ${n} blocks`, {cls: 'mod', aria: `vision encoder ${v.type}, ${n} blocks (width ${v.d})`, prio: 1, clamp: true, ks: [0, 1, 2, 3, 4, 5, 6],
      over: [-1, 1].map(q => [ctr(0) - E, VIS.endX + ER].map(X => new THREE.Vector3(X, vy + VIS.h * .5, z + q * VIS.d / 2)))});
    for (let i = 0; i < n; i++) {
      const before = K != null && i < K, after = K != null && i > K, x = ctr(i) - (before ? E : 0) + (after ? ER : 0), oid = `vis:${i}`, aria = `vision block ${i}${v.feature_layers?.includes(i + 1) ? ' (its output goes to the projector)' : ''}`;
      const ve = visEdits[i], badges = (bx) => (ve?.badges || []).forEach((b, j) => { label(new THREE.Vector3(bx, vy + VIS.h / 2 + 1, z), b.text, {oid: b.oid, cls: `badge cl-${b.cls}${b.off ? ' off' : ''}`, dy: -j * 28, when: lv => lv !== 'model'}); if (before) earlyLabel(); else if (after) lateLabel(); });   // a stack item on this block: its badge, as above a language-model layer
      if (i === K) {
        buildVisBlock(K, v, plan, slotL, z, vy);
        label(new THREE.Vector3(slotL + .8, 0, z + VIS.d / 2 + 1.2), `V${i}`, {oid, aria: `${aria}: click to close`, cls: 'lay', when: () => !visSub});   // an opened module's title names the block
        badges(slotL + plan.total / 2);
        continue;
      }
      const slab = box(x, 0, z, .6, VIS.h, VIS.d, lo.clone().multiplyScalar(.22), {glass: true, tint: lo.clone().lerp(new THREE.Color('#ffffff'), .15), oid, aria: `${aria}: click to open${ve ? ' · edited' : ''}${visRew?.vals[i] != null ? ` · rewrites ${visRew.vals[i].toFixed(3)} (1 − cos)` : ''}`});   // a closed layer: the same glass plate as the language model's
      markBox(slab, pickCls(ve?.hl.blk)); badges(x);
      if (visRew?.vals[i] != null) tintSlab(slab, visRew.vals[i] / visRew.max);                  // vision_layers: tinted by how much the block rewrites
      if (visFocus === i) lightBlock(slab);                                                    // the block the last result is about
      const hitBox = new THREE.Mesh(new THREE.BoxGeometry(VIS.pitch * .92, VIS.h + 1, VIS.d + 1.5), new THREE.MeshBasicMaterial({visible: false}));    // an invisible, thicker pick target over the slab's footprint (the closed column's spacing is unchanged)
      Object.defineProperty(hitBox, 'visible', {get: () => slab.visible, set: () => {}});
      hitBox.userData = {oid, aria: slab.userData.aria, proxy: true, edges: slab.userData.edges, get hl() { return slab.userData.hl; }}; slab.add(hitBox); pick.push(hitBox);
      if (before) early(slab); else if (after) late(slab);
      { label(new THREE.Vector3(x, 0, z + VIS.d / 2 + 1.2), `V${i}`, {oid, aria, cls: 'lay', when: () => { const st_ = labStep(every, pxVis); return i % st_ === 0 || (i === n - 1 && ((n - 1) % st_) * pxVis >= LAB_PX); }}); if (before) earlyLabel(); else if (after) lateLabel(); }
    }
    // projector
    const pj = v.projector, pw = 2.2;
    const pe = visEdits.proj, pbox = box(PX, vy - 1.8, z, pw, 3.6, 4.4, C.io, {oid: 'vproj', aria: `projector ${pj?.type || ''}: vision features -> language model embeddings${pe ? ' · edited' : ''}`}); late(pbox);
    markBox(pbox, pickCls(pe?.hl.blk)); if (visFocus === 'proj') lightBlock(pbox);
    (pe?.badges || []).forEach((b, j) => { label(new THREE.Vector3(PX, vy + 4.6, z), b.text, {oid: b.oid, cls: `badge cl-${b.cls}${b.off ? ' off' : ''}`, dy: -j * 28, when: lv => lv !== 'model'}); lateLabel(); });   // as on LM layers: in the model view the red tint marks it, the badge would cover the titles
    label(new THREE.Vector3(PX, vy + 2.4, z), 'projector', {oid: 'vproj', aria: `projector ${pj?.type || ''}`, cls: 'mod', prio: 0}); lateLabel();
    // the link from the projector into the language model's input: its output replaces the image tokens' embeddings
    const a = new THREE.Vector3(PX + pw / 2, vy, z), b = new THREE.Vector3(-5.9, STREAM.y, -2.4), at = f => a.x + (b.x - a.x) * f;
    const pts = [a, new THREE.Vector3(at(.39), vy + 2.5, z * .7), new THREE.Vector3(at(.69), STREAM.y - .5, z * .3), b];
    tube(pts, lo.clone().multiplyScalar(1.5), .13); visLink = new THREE.CatmullRomCurve3(pts);
    const dir = b.clone().sub(new THREE.Vector3(-8.2, STREAM.y - .4, z * .25)).normalize();
    const cone = new THREE.Mesh(new THREE.ConeGeometry(.5, 1.3, 10), new THREE.MeshBasicMaterial({color: lo.clone().multiplyScalar(1.5)}));
    cone.position.copy(b).addScaledVector(dir, -.5); cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir); world.add(cone);
    label(new THREE.Vector3(-10.5, STREAM.y + 1.6, z * .45), 'image tokens → embedding', {cls: 'ghost-lbl', prio: 2, clamp: true, ks: [0, 1, 2, 3, 4, -1, -2]});
    // the image: a small textured plane at the start of the column
    const imgName = st.model?.image || null, imgVer = st.model?.image_version ?? st.structure?.vision?.image_version ?? 0;
    const name = imgName ? `${imgName}#${imgVer}` : null;      // cache key = file name + the server's image version, so a replaced picture reloads
    if (name && visImg.name !== name) loadVisImage(name);
    if (name && visImg.name === name && visImg.el) {
      const t = new THREE.Texture(visImg.el); t.colorSpace = THREE.SRGBColorSpace; t.needsUpdate = true;
      const nw = visImg.el.naturalWidth || 1, nh = visImg.el.naturalHeight || 1, iw = nw >= nh ? IMG : IMG * nw / nh, ih = nh >= nw ? IMG : IMG * nh / nw;   // the picture's own aspect, inside an IMG x IMG box
      const icx = x0 + 7 - iw / 2 - E, icy = ih / 2;                    // the right edge is where the old 7-wide plane ended (clear of V0), the bottom stands on the floor
      const pl = new THREE.Mesh(new THREE.PlaneGeometry(iw, ih), new THREE.MeshBasicMaterial({map: t, side: THREE.DoubleSide, toneMapped: false}));
      pl.position.set(icx, icy, z); world.add(pl); early(pl);
      const pick1 = new THREE.Mesh(new THREE.PlaneGeometry(iw, ih), new THREE.MeshBasicMaterial({visible: false, side: THREE.DoubleSide}));    // a pick target of its own: the plane itself stays out of the fade / glow passes
      Object.defineProperty(pick1, 'visible', {get: () => pl.visible, set: () => {}});
      pick1.userData = {imgPlane: true, aria: `image: ${imgName} · click to zoom in`}; pl.add(pick1); pick.push(pick1);
      imgBox = new THREE.Box3().setFromCenterAndSize(pl.position.clone(), new THREE.Vector3(iw, ih, .2));
      imgGeo = {x: icx - iw / 2, y: icy + ih / 2, w: iw, h: ih, z};
      const fr = new THREE.LineSegments(new THREE.EdgesGeometry(pl.geometry), new THREE.LineBasicMaterial({color: lo.clone().multiplyScalar(1.4)})); fr.position.copy(pl.position); world.add(fr); early(fr);
      if (visHeat && !visHeat.hidden) {                                   // the tool's per-patch grid, stretched over the whole image like the plots' overlay
        const ht = new THREE.CanvasTexture(visHeat.canvas); ht.colorSpace = THREE.SRGBColorSpace; ht.magFilter = THREE.NearestFilter; ht.minFilter = THREE.LinearFilter; ht.generateMipmaps = false;
        const hp = new THREE.Mesh(new THREE.PlaneGeometry(iw, ih), new THREE.MeshBasicMaterial({map: ht, transparent: true, side: THREE.DoubleSide, toneMapped: false, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2}));
        hp.position.set(pl.position.x, pl.position.y, z + .03); hp.renderOrder = 2; hp.userData = {heat: true}; world.add(hp); pick.push(hp); early(hp);
      }
      if (visPatch) {                                                    // wb:showpatch: the patch block outlined on the picture
        const g = visHeat?.grid, vg = st.model?.grid ?? st.structure?.vision?.grid, R = visPatch.rows || g?.rows || vg?.[0], Cc = visPatch.cols || g?.cols || vg?.[1];
        if (R > 0 && Cc > 0) {
          const r0 = Math.max(0, Math.min(visPatch.r0, visPatch.r1)), r1 = Math.min(R - 1, Math.max(visPatch.r0, visPatch.r1)), c0 = Math.max(0, Math.min(visPatch.c0, visPatch.c1)), c1 = Math.min(Cc - 1, Math.max(visPatch.c0, visPatch.c1));
          const X = c => icx - iw / 2 + c / Cc * iw, Y = r => icy + ih / 2 - r / R * ih, xa = X(c0), xb = X(c1 + 1), ya = Y(r0), yb = Y(r1 + 1), grp = new THREE.Group();
          const fillM = new THREE.Mesh(new THREE.PlaneGeometry(xb - xa, ya - yb), new THREE.MeshBasicMaterial({color: C.accent, transparent: true, opacity: .22, depthWrite: false, side: THREE.DoubleSide}));
          fillM.position.set((xa + xb) / 2, (ya + yb) / 2, 0); grp.add(fillM);
          for (const k of [0, .05]) {                                        // two nested outlines read as a thick line
            const ln = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([[xa - k, ya + k], [xb + k, ya + k], [xb + k, yb - k], [xa - k, yb - k]].map(([a, b]) => new THREE.Vector3(a, b, 0))), new THREE.LineBasicMaterial({color: new THREE.Color(C.accent).multiplyScalar(2)}));
            grp.add(ln);
          }
          grp.position.z = z + .07; grp.renderOrder = 4; grp.traverse(o => { o.renderOrder = 4; if (o.material) o.material.depthTest = false; });
          world.add(grp); early(grp); visPatch.mesh = grp;
        }
      }
      label(new THREE.Vector3(icx, -1.6, z + .3), short(imgName, 22), {cls: 'mod', aria: `image: ${imgName}`, under: true, prio: 3, ks: [0, 1, 2]}); earlyLabel();
    }
    const bb = new THREE.Box3(); for (let i = build0; i < world.children.length; i++) bb.expandByObject(world.children[i]);
    visBox = bb;
    if (visRew) { const ks = Object.keys(visRew.vals), top = ks.reduce((a, k) => visRew.vals[k] > visRew.vals[a] ? k : a, ks[0]); legendShow.push({title: 'Vision blocks', rows: [[SW.vis, 'Tint', `how much each block changes the residual stream: dark blue = little, gold = most (V${top}: ${visRew.vals[top].toFixed(3)}); the next result clears it`]]}) }
    if (visFocus != null) notes.push(`${visFocus === 'proj' ? 'the projector' : 'vision block V' + visFocus} is lit: the last result reads it · cleared by the next result`);
  }

  // ---------- light: fibres through the plates (model view) and sparks along the stream (layer / component view)
  const lerpMix = (a, b, t) => new THREE.Color(a).lerp(new THREE.Color(b), t);
  // ---------- the model as measured: residual stream, activations of the prompt, strongest units, layer-to-layer agreement (one prompt, last token)
  let trace = {key: '', busy: false, data: null, err: '', dataKey: '', dataBase: '', moved: false};     // dataKey / dataBase: the state / the model and prompt that `data` was read for
  const traceBase = () => JSON.stringify([st.structure?.model?.source, st.moe.prompt]);
  const traceDrawable = () => !!trace.data && trace.dataBase === traceBase() && trace.data.n === nL();    // same model, layers and prompt: may be drawn, if out of date only faded
  const traceFresh = () => traceDrawable() && !trace.busy && trace.key === traceKey() && trace.dataKey === trace.key;   // only then may its numbers be read as current
  const traceKey = () => `${st.structure?.model?.source}|${st.moe.prompt}|${(st.stack || []).map(i => i.id + ':' + i.enabled).join()}|${JSON.stringify(st.loraState)}`;
  function residInfo(L) {                               // what the trace says about layer L, read at the moment of asking; [] while it is missing or out of date
    const T = trace.data;
    if (!traceFresh()) return [];
    return [L ? `turned the residual by ${(T.rew[L] * 100).toFixed(0)}% (1 − cosine, last token)` : 'layer 0: nothing before it to compare with',
      `size ${T.norm[L].toFixed(1)}`, ...(T.outliers.length ? [`ignoring huge dims ${T.outliers.join(', ')}`] : [])];
  }
  // 503 = a job holds the model: not an error. One timer asks again (3 s doubling to 15 s), and the jobs poll asks at once when the job ends.
  const TRACE_WAIT = 'waiting for the running job to finish…';
  let traceTimer = 0, traceDelay = 3000;
  function ensureTrace(again = false) {
    const key = traceKey(), base = traceBase();
    if (trace.busy && trace.key !== key) trace.moved = true;    // the answer on its way may be for another state
    if (trace.busy || (trace.key === key && !again)) return;
    clearTimeout(traceTimer); traceTimer = 0;            // a retry that was waiting is replaced by this request
    if (trace.key !== key) { trace.err = ''; traceDelay = 3000; }
    trace.busy = true; trace.key = key; trace.moved = false;
    const q = encodeURIComponent(st.moe.prompt);
    Promise.all([api('/api/model/act_img?prompt=' + q), api('/api/model/resid_img?prompt=' + q)])
      .then(([act, res]) => {
        trace.data = analyse(act, res); trace.busy = false; trace.err = ''; trace.dataBase = base; trace.dataKey = trace.moved ? '' : key;
        if (trace.moved) trace.key = '';                   // changed while it was being read: out of date, ask again
        build();
      })
      .catch(e => {
        trace.busy = false;
        if (e.status !== 503 || !traceDrawable()) trace.data = null;     // busy: the last beam stays, faded
        if (e.status !== 503) { trace.err = 'could not read the activations: ' + e.message; toast(trace.err, 'err'); build(); return; }
        const told = trace.err === TRACE_WAIT; trace.err = TRACE_WAIT;
        traceTimer = setTimeout(() => ensureTrace(true), traceDelay); traceDelay = Math.min(15000, traceDelay * 2);
        if (!told || trace.key !== traceKey()) build();  // (no rebuild for every further "still busy")
      });
  }
  function analyse(act, res) {
    const n = res.layers.length, d = res.layers[0].n, R = res.layers.map(l => unb64(l.b64, l.n));
    const mean = new Float32Array(d); for (const v of R) for (let i = 0; i < d; i++) mean[i] += Math.abs(v[i]) / n;
    const out = [...mean.keys()].sort((a, b) => mean[b] - mean[a]).slice(0, 4), drop = new Uint8Array(d); out.forEach(i => { drop[i] = 1; });   // massive-activation dims swamp every norm and cosine
    const S = R.map(v => Float32Array.from(v, (x, i) => drop[i] ? 0 : x));
    const dot = (a, b) => { let t = 0; for (let i = 0; i < a.length; i++) t += a[i] * b[i]; return t; }, nrm = v => Math.sqrt(dot(v, v)) || 1e-9;
    const norm = S.map(nrm), D = S.map((v, L) => Float32Array.from(v, (x, i) => x - (L ? S[L - 1][i] : 0))), dn = D.map(nrm);
    const rew = S.map((v, L) => L ? 1 - dot(v, S[L - 1]) / (norm[L] * norm[L - 1]) : 1);
    const arcs = []; for (let i = 0; i < n; i++) for (let j = i + 2; j < n && j - i <= 12; j++) { const c = dot(D[i], D[j]) / (dn[i] * dn[j]); if (Math.abs(c) > .25) arcs.push([i, j, c]); }
    arcs.sort((a, b) => Math.abs(b[2]) - Math.abs(a[2]));
    const pct = (key) => { const all = []; act.layers.forEach(l => { const o = l[key]; const v = unb64(o.b64, o.n); for (let i = 0; i < v.length; i++) all.push(Math.abs(v[i])); }); all.sort((a, b) => a - b); return all[Math.floor(all.length * .995)] || 1e-9; };
    const pa = pct('attn_heads'), pm = pct('mlp_neurons');
    return {n, norm, rew, arcs: arcs.slice(0, 22), pa, pm, outliers: out, tokens: act.tokens,
      attn: act.layers.map(l => unb64(l.attn_heads.b64, l.attn_heads.n)), mlp: act.layers.map(l => unb64(l.mlp_neurons.b64, l.mlp_neurons.n))};
  }
  function headNorms(L, nh) {                           // per-head output norm of layer L, scaled to its strongest head (0..1)
    const v = trace.data.attn[L], len = Math.ceil(v.length / nh), nr = []; let mx = 1e-9;
    for (let h = 0; h < nh; h++) { let t = 0; for (let i = h * len; i < Math.min(v.length, (h + 1) * len); i++) t += v[i] * v[i]; nr.push(Math.sqrt(t / len)); mx = Math.max(mx, nr[h]); }
    return nr.map(x => x / mx);
  }
  const TRACE_POS = new THREE.Color('#9fd27a'), TRACE_NEG = new THREE.Color('#f2a6c8');
  const TUBE_COL = new THREE.Color('#ece6d6'), TUBE_SW = 'linear-gradient(90deg,#4d4b46,#ece6d6)';      // the tube has one hue: brightness is its only signal
  function faceTexture(a, m, pa, pm) {            // 64 x 64 cells: bottom half = MLP, top half = attention; R = positive part, G = negative part (bytes: they mip-map for free)
    const data = new Uint8Array(64 * 64 * 4);
    const put = (vals, row0, p) => { for (let i = 0; i < Math.min(vals.length, 2048); i++) { const o = ((row0 + (i >> 6)) * 64 + (i & 63)) * 4, v = Math.sign(vals[i]) * Math.sqrt(Math.abs(vals[i]) / p); data[o] = Math.min(1, Math.max(0, v)) * 255; data[o + 1] = Math.min(1, Math.max(0, -v)) * 255; data[o + 3] = 255; } };
    put(m, 0, pm); put(a, 32, pa);
    const t = new THREE.DataTexture(data, 64, 64, THREE.RGBAFormat); t.magFilter = THREE.NearestFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.needsUpdate = true; return t;
  }
  const FACE_W = SLAB.d - 1, FACE_H = SLAB.h - 1.5;
  function ribbon(curve, segs, str, col, layerAt, out) {                 // a camera-facing strip along a bezier: one vertex pair per sample
    const pts = curve.getPoints(segs), base = out.pos.length / 3;
    pts.forEach((p, q) => {
      const t = q / segs, nx = pts[Math.min(q + 1, segs)], pv = pts[Math.max(q - 1, 0)], dir = nx.clone().sub(pv).normalize();
      for (const side of [-1, 1]) { out.pos.push(p.x, p.y, p.z); out.dir.push(dir.x, dir.y, dir.z); out.side.push(side); out.t.push(t); out.L.push(layerAt(t)); out.str.push(str); out.col.push(col.r, col.g, col.b); }
    });
    for (let q = 0; q < segs; q++) { const i = base + q * 2; out.idx.push(i, i + 1, i + 2, i + 1, i + 3, i + 2); }
  }
  function fadeBeam(obj) {                              // an out-of-date beam: same shapes, dim (under the bloom threshold), no travelling pulses
    obj.traverse(o => {
      const m = o.material; if (!m?.fragmentShader) return;
      if (m.uniforms.uTime) m.uniforms.uTime = {value: 0};       // at time 0 the pulse sits before layer 0
      m.fragmentShader = m.fragmentShader.replace(/\}\s*$/, ' gl_FragColor.rgb *= .35; }');
    });
  }
  function buildTrace(T, n, old) {
    const grp = new THREE.Group(), cy = SLAB.h / 2, px = L => slabs[L].position.x, xs0 = px(0), xs1 = px(n - 1), x0 = -4, x1 = xEnd() + 4.5;
    const lo = Math.log(Math.min(...T.norm)), hi = Math.log(Math.max(...T.norm)), rad = L => .28 + .9 * (hi > lo ? (Math.log(T.norm[L]) - lo) / (hi - lo) : .5);
    // (1) the residual stream: a tube through the middle of every plate. thickness = size (log), brightness = how much the layer before that stretch turned it
    const mxRew = Math.max(0, ...T.rew.slice(1, n)), level = L => L > 0 && mxRew > 0 ? Math.max(0, T.rew[L]) / mxRew : 0;   // layer 0 and before it: nothing to compare with
    const makeTube = (target, yMid, yEnd, rs) => {
      const ring = 18, steps = Math.ceil((x1 - x0) / 1.1), pos = [], nor = [], rew = [], u = [], idx = [];
      const tOf = x => { if (x <= xs0 || n < 2) return (x - xs0) / P; if (x >= xs1) return n - 1 + (x - xs1) / P; let i = 0; while (i < n - 2 && px(i + 1) < x) i++; return i + (x - px(i)) / (px(i + 1) - px(i)); };
      const at = (x, f) => { const t = Math.max(0, Math.min(n - 1, tOf(x))), i = Math.floor(t), j = Math.min(n - 1, i + 1), k = t - i; return f(i) * (1 - k) + f(j) * k; };
      const ease = t => { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); };
      const cuts = [];                                   // [x, level]: evenly spaced rings, plus two at every plate so the brightness steps there
      for (let L = 0; L < n; L++) cuts.push([px(L), level(L - 1)], [px(L), level(L)]);
      for (let s = 0; s <= steps; s++) { const x = x0 + (x1 - x0) * s / steps; let L = n - 1; while (L >= 0 && px(L) > x) L--; if (L < 0 || Math.abs(px(L) - x) > 1e-6) cuts.push([x, level(L)]); }
      cuts.sort((a, b) => a[0] - b[0]);                  // stable: at a plate the ring of the stretch before it stays first
      for (const [x, rw] of cuts) {
        const y = yEnd + (yMid - yEnd) * ease((x - x0) / (xs0 - 3 - x0)) * (1 - ease((x - (xs1 + 3)) / (x1 - xs1 - 3))), r = rs * at(x, rad) * (x < xs0 ? ease((x - x0) / (xs0 - x0)) * .6 + .4 : x > xs1 ? 1 - ease((x - xs1) / (x1 - xs1)) * .5 : 1);
        for (let q = 0; q < ring; q++) { const a = q / ring * Math.PI * 2, c = Math.cos(a), sn = Math.sin(a); pos.push(x, y + c * r, sn * r); nor.push(0, c, sn); rew.push(rw); u.push(tOf(x)); }
      }
      for (let s = 0; s < cuts.length - 1; s++) for (let q = 0; q < ring; q++) { const a = s * ring + q, b = s * ring + (q + 1) % ring; idx.push(a, b, a + ring, b, b + ring, a + ring); }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('aN', new THREE.Float32BufferAttribute(nor, 3));
      g.setAttribute('aRew', new THREE.Float32BufferAttribute(rew, 1)); g.setAttribute('aU', new THREE.Float32BufferAttribute(u, 1)); g.setIndex(idx);
      const tube = new THREE.Mesh(g, new THREE.ShaderMaterial({uniforms: {uTime: FLOW.uTime, uMax: {value: n}, uC: {value: TUBE_COL}, uSplit: SPLIT}, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
        vertexShader: `${WARP_GLSL}
          attribute vec3 aN; attribute float aRew; attribute float aU; varying vec3 vN; varying vec3 vV; varying float vR; varying float vU;
          void main(){ vec4 mv = modelViewMatrix * vec4(warpP(position), 1.); vN = normalMatrix * aN; vV = -mv.xyz; vR = aRew; vU = aU; gl_Position = projectionMatrix * mv; }`,
        fragmentShader: `uniform float uTime, uMax; uniform vec3 uC; varying vec3 vN; varying vec3 vV; varying float vR; varying float vU;
          void main(){ float fr = pow(1. - abs(dot(normalize(vN), normalize(vV))), 2.5); float sweep = mod(uTime * 3.2, uMax + 8.) - 4.; float pulse = exp(-pow(vU - sweep, 2.) * .6);
            float i = mix(.02, .55, pow(max(vR, 0.), 1.6)) * (.5 + fr) * (1. + .5 * pulse); gl_FragColor = vec4(uC * min(i, .7), 1.); }`}));   // the pulse scales, so dim stays dim; the cap keeps both faces under the bloom threshold
      tube.frustumCulled = false; tube.renderOrder = 2; target.add(tube);
    };
    const tg = new THREE.Group(); tg.userData.warp = true; makeTube(tg, cy, cy, 1); if (old) fadeBeam(tg); world.add(tg);      // the stream stays in every view
    // (2) the plates carry the prompt's activations: a dot per bin (top half attention heads, bottom half MLP neurons), green = +, pink = -
    const texs = [], texOf = L => (texs[L] ??= faceTexture(T.attn[L], T.mlp[L], T.pa, T.pm));
    const faceMat = (tex, v0, vs, cells, solid = 0) => new THREE.ShaderMaterial({uniforms: {uSolid: {value: solid}, uTex: {value: tex}, uPos: {value: TRACE_POS}, uNeg: {value: TRACE_NEG}, uV: {value: new THREE.Vector2(v0, vs)}, uCells: {value: new THREE.Vector2(...cells)}}, transparent: true, depthWrite: false, blending: solid ? THREE.NormalBlending : THREE.AdditiveBlending, side: THREE.DoubleSide,
        vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
        fragmentShader: `uniform sampler2D uTex; uniform vec3 uPos, uNeg; uniform vec2 uV, uCells; uniform float uSolid; varying vec2 vUv;
          void main(){ vec2 g = vUv * uCells; float fw = max(fwidth(g.x), 1e-4); float d = length(fract(g) - .5); float disc = 1. - smoothstep(.36 - fw, .36 + fw, d); float k = smoothstep(.4, .12, fw);
            vec4 t = texture2D(uTex, vec2(vUv.x, uV.x + vUv.y * uV.y)); float mg = max(t.r, t.g); float e = (.12 + 2.2 * mg * mg + .5 * mg) * (1. + uSolid * 2.2); vec3 c = (uPos * t.r + uNeg * t.g) * e;
            float mid = (1. - smoothstep(.0, .012, abs(vUv.y - .5))) * step(.9, uV.y); c += vec3(.5, .55, .6) * (.05 * mid);
            gl_FragColor = vec4((c * mix(.6, disc, k)) + vec3(.5, .55, .6) * .02 * disc * k + uSolid * vec3(.05, .055, .06), 1.); }`});
    const faceGeo = new THREE.PlaneGeometry(FACE_W, FACE_H);
    for (let L = 0; L < n; L++) {
      const m = new THREE.Mesh(faceGeo, faceMat(texOf(L), 0, 1, [64, 64]));
      m.rotation.y = -Math.PI / 2; m.position.set(px(L) - SLAB.w / 2 - .03, cy, 0); m.renderOrder = 1; m.frustumCulled = false; grp.add(m);
    }
    // (3) fibres: the 10 + 10 strongest bins of every plate reach into the stream (brightness = activation / the global scale)
    {
      const o = {pos: [], dir: [], side: [], t: [], L: [], str: [], col: [], idx: []}, K = 10;
      for (let L = 0; L < n; L++) for (const [vals, row0, p] of [[T.attn[L], 32, T.pa], [T.mlp[L], 0, T.pm]]) {
        const top = Array.from({length: Math.min(vals.length, 2048)}, (_, i) => i).sort((i, j) => Math.abs(vals[j]) - Math.abs(vals[i])).slice(0, K);
        for (const i of top) {
          const u = ((i & 63) + .5) / 64, v = (row0 + (i >> 6) + .5) / 64, s = Math.min(1, Math.abs(vals[i]) / p);
          const a = new THREE.Vector3(px(L) - SLAB.w / 2 - .06, cy + (v - .5) * FACE_H, (u - .5) * FACE_W), e = new THREE.Vector3(px(L) + 3.6, cy, (u - .5) * .35);
          const c = new THREE.Vector3(px(L) + 1, a.y * .45 + cy * .55, a.z * .6);
          ribbon(new THREE.QuadraticBezierCurve3(a, c, e), 14, s, vals[i] >= 0 ? TRACE_POS : TRACE_NEG, t => L + t * .6, o);
        }
      }
      ribbonMesh(grp, o, .32, n, 3);
    }
    // (4) arcs between layers whose updates point the same way (green) or against each other (pink)
    {
      const o = {pos: [], dir: [], side: [], t: [], L: [], str: [], col: [], idx: []};
      for (const [i, j, c] of T.arcs) {
        const top = SLAB.h + 1 + .75 * (j - i), a = new THREE.Vector3(px(i), SLAB.h + .2, 0), e = new THREE.Vector3(px(j), SLAB.h + .2, 0), dx = e.x - a.x;
        ribbon(new THREE.CubicBezierCurve3(a, new THREE.Vector3(a.x + dx * .12, top, 0), new THREE.Vector3(e.x - dx * .12, top, 0), e), 24, Math.min(1, Math.abs(c) * 1.4), c > 0 ? TRACE_POS : TRACE_NEG, t => i + t * (j - i), o);
      }
      ribbonMesh(grp, o, .26, n, 3);
    }
    // layer / component view: every attention / MLP plate stands on the stream; dots on it = its heads / strongest neurons, strands = what it hands to the add node
    if (st.view.level !== 'component') {
      const gd = new THREE.Group(), o = {pos: [], dir: [], side: [], t: [], L: [], str: [], col: [], idx: []}, SY = STREAM.y, nh = st.structure?.model?.n_heads || 16;
      const PINK = new THREE.Color(C.attn).multiplyScalar(1.5), GREEN = new THREE.Color(C.mlp).multiplyScalar(1.5), P2 = [], S2 = [], C2 = [];
      for (let L = 0; L < n; L++) for (const m of Object.values(layout[L].mods)) {
        if (m.kind !== 'attn' && m.kind !== 'mlp') continue;
        const att = m.kind === 'attn', vals = att ? T.attn[L] : T.mlp[L], p = att ? T.pa : T.pm, col = att ? PINK : GREEN, xf = (m.x0 + m.x1) / 2 - .34, Rr = m.dim.h * .85;
        const E = new THREE.Vector3(m.ring ?? m.x1 + .6, SY, 0), items = [];
        if (att) {                                                     // 16 head discs on a circle round the stream: size = the norm of the head's output (before o_proj)
          const len = Math.ceil(vals.length / nh); let mx = 1e-9; const nr = [];
          for (let h = 0; h < nh; h++) { let t = 0; for (let i = h * len; i < Math.min(vals.length, (h + 1) * len); i++) t += vals[i] * vals[i]; nr.push(Math.sqrt(t / len)); mx = Math.max(mx, nr[h]); }
          for (let h = 0; h < nh; h++) { const a = h / nh * Math.PI * 2; items.push({pos: new THREE.Vector3(xf, SY + Rr * Math.sin(a), Rr * Math.cos(a)), s: nr[h] / mx}); }
        } else {                                                       // the strongest neuron bins, laid out as a polar fan round the stream (angle = column, radius = row)
          const top = Array.from({length: Math.min(vals.length, 2048)}, (_, i) => i).sort((i, j) => Math.abs(vals[j]) - Math.abs(vals[i])).slice(0, 220);
          top.forEach((i, rank) => { const a = (i & 63) / 64 * Math.PI * 2, r = 1.5 + ((i >> 6) / 32) * (Rr - 1.3), s = Math.min(1, Math.sqrt(Math.abs(vals[i]) / p)); if (s > .12) items.push({pos: new THREE.Vector3(xf, SY + r * Math.sin(a), r * Math.cos(a)), s, strand: rank < 24}); });
        }
        for (const it of items) {
          P2.push(it.pos.x, it.pos.y, it.pos.z); S2.push(.35 + .9 * it.s); C2.push(col.r * (.5 + 1.2 * it.s), col.g * (.5 + 1.2 * it.s), col.b * (.5 + 1.2 * it.s));
          if (att || it.strand) ribbon(new THREE.QuadraticBezierCurve3(it.pos, new THREE.Vector3((it.pos.x + E.x) / 2 + .5, (it.pos.y + SY) / 2, it.pos.z * .55), E), 14, att ? it.s * .9 + .1 : it.s, col.clone(), t => L + t * .6, o);
        }
      }
      ribbonMesh(gd, o, .32, n, 3);
      if (P2.length) {
        const g3 = new THREE.BufferGeometry(); g3.setAttribute('position', new THREE.Float32BufferAttribute(P2, 3)); g3.setAttribute('aS', new THREE.Float32BufferAttribute(S2, 1)); g3.setAttribute('aC', new THREE.Float32BufferAttribute(C2, 3));
        const dots = new THREE.Points(g3, new THREE.ShaderMaterial({uniforms: {uPx: {value: Math.min(window.devicePixelRatio || 1, 2)}}, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
          vertexShader: `attribute float aS; attribute vec3 aC; uniform float uPx; varying vec3 vC; void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.); gl_PointSize = aS * 22. * uPx * (60. / -mv.z) + 1.; vC = aC; gl_Position = projectionMatrix * mv; }`,
          fragmentShader: 'varying vec3 vC; void main(){ float a = smoothstep(.5, .12, length(gl_PointCoord - .5)); gl_FragColor = vec4(vC * a, 1.); }'}));
        dots.frustumCulled = false; dots.renderOrder = 4; gd.add(dots);
      }
      if (old) fadeBeam(gd);
      world.add(gd); detail.push(gd);
      legendShow.push({title: 'In Layer view', rows: [[SW.dots, 'Dots on a plate', 'attention heads (bigger = stronger output) or the strongest MLP neurons'], [SW.stream, 'Strands', 'what they hand to the ring, where the result is added to the stream'],
        [SW.resid, 'Tile', 'the residual vector between two layers']]});
    }
    troughOff = true;
    if (old) fadeBeam(grp);
    grp.renderOrder = 2; grp.userData.warp = true; world.add(grp); fibres = grp;
    legendShow.push({title: old ? 'The stream (from before the last change)' : 'The stream', rows: [[TUBE_SW, 'Tube', `the residual stream at the last token: thicker = larger, brighter = the layer just before that stretch turned its direction more${old ? '' : ' (hover a layer for the number)'}`],
      [SW.dots, 'Dots along it', `what fires at the last token ${JSON.stringify(T.tokens[T.tokens.length - 1])}: heads on top, MLP neurons below; green = positive, pink = negative`],
      [SW.mlp, 'Fine lines', 'the 20 strongest of those in each layer'], [SW.arcs, 'Arcs above', 'two layers whose changes agree (green) or cancel out (pink)']]});
  }
  function ribbonMesh(grp, o, width, n, order, base = .3, open = {value: 9}) {
    if (!o.pos.length) return;
    const g = new THREE.BufferGeometry(), f = (k, a, c) => g.setAttribute(k, new THREE.Float32BufferAttribute(a, c));
    f('position', o.pos, 3); f('aDir', o.dir, 3); f('aSide', o.side, 1); f('aT', o.t, 1); f('aL', o.L, 1); f('aStr', o.str, 1); f('aCol', o.col, 3); g.setIndex(o.idx);
    const m = new THREE.Mesh(g, new THREE.ShaderMaterial({uniforms: {uTime: FLOW.uTime, uMax: {value: n}, uW: {value: width}, uBase: {value: base}, uOpen: open, uSplit: SPLIT}, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      vertexShader: `${WARP_GLSL}
        attribute vec3 aDir; attribute float aSide, aT, aL, aStr; attribute vec3 aCol; uniform float uTime, uMax, uW, uBase, uOpen; varying vec3 vC; varying float vS;
        void main(){ vec4 mv = modelViewMatrix * vec4(warpP(position), 1.); vec3 tv = normalize(mat3(modelViewMatrix) * aDir); vec3 sd = normalize(cross(tv, vec3(0., 0., 1.)) + vec3(1e-5));
          float w = uW * (.45 + aStr) * pow(sin(3.14159 * aT), .5) * clamp(uOpen * 4.2 - aL, 0., 1.); mv.xyz += sd * aSide * w;
          float sweep = mod(uTime * 3.2, uMax + 8.) - 4.; float pulse = exp(-pow(aL - sweep, 2.) * .8);
          vC = aCol * (.22 + 1.4 * aStr) * (uBase + 1.7 * pulse); vS = aSide; gl_Position = projectionMatrix * mv; }`,
      fragmentShader: 'varying vec3 vC; varying float vS; void main(){ float x = vS * vS; gl_FragColor = vec4(vC * (exp(-x * 9.) + .22 * exp(-x * 2.5)), 1.); }'}));
    m.frustumCulled = false; m.renderOrder = order; grp.add(m);
  }

  function buildFlow() {
    if (isFile()) return;                                            // nothing is measured: no stream traces, dots or playhead
    const n = nL(), r = rng(11);
    const x0 = -4, x1 = xEnd() + 4.5, yIn = STREAM.y + 1.2, green = new THREE.Color(css('--accent'));
    // --- the fibres are the router's real decisions: every expert is a node on its layer's plate (size = router probability for the chosen
    // token), and a fibre joins each expert picked in one layer to each expert picked in the next, as bright as the product of their weights.
    const anyMoe = layers().some(l => l.modules.some(m => m.moe));
    if (anyMoe) ensureMoe();
    const mv = st.moe, data = anyMoe ? mv.data : null, ntok = data?.tokens?.length || 0, tok = ntok ? Math.max(0, Math.min(mv.tok < 0 ? ntok - 1 : mv.tok, ntok - 1)) : -1;
    const EXP = EXPERT_COLORS.map(c => new THREE.Color(c));
    routeTok = tok;
    routeInfo = [];                                   // per layer: {E, k, nodes: [{e, pos, p, w, chosen}]}
    for (let L = 0; L < n; L++) {
      const mi = layers()[L].modules.find(m => m.moe)?.moe, R = data?.layers?.[L], px = slabs[L]?.position.x ?? L * P;
      if (!mi) { routeInfo.push({E: 1, k: 1, x: px, nodes: [{e: 0, pos: new THREE.Vector3(px, SLAB.h / 2, 0), p: 1, w: 1, chosen: true, dense: true}]}); continue; }
      const E = mi.num_experts, nc = Math.ceil(Math.sqrt(E * 1.6)), nr = Math.ceil(E / nc), gz = Math.min(2.6, (SLAB.d - 3.4) / Math.max(1, nc - 1)), gy = Math.min(3, (SLAB.h - 5) / Math.max(1, nr - 1));
      const idx = R && tok >= 0 ? R.idx[tok] : [], w = R && tok >= 0 ? R.w[tok] : [], probs = R && tok >= 0 ? R.probs[tok] : null;
      routeInfo.push({E, k: mi.top_k || idx.length || 1, x: px, nodes: Array.from({length: E}, (_, e) => {
        const col = e % nc, row = Math.floor(e / nc), at = idx.indexOf(e);
        return {e, pos: new THREE.Vector3(px, SLAB.h + 1.3 + row * .9, (col - (nc - 1) / 2) * Math.min(.9, (SLAB.d - 2) / Math.max(1, nc))), p: probs ? probs[e] : 1 / E, w: at >= 0 ? w[at] : 0, chosen: at >= 0};
      })});
    }
    if (!dit()) ensureTrace();
    if (dit()) { /* no prompt trace: dit.js draws each block's map */ } else if (traceDrawable()) {
      const old = !traceFresh(); buildTrace(trace.data, n, old);
      if (old) notes.push(`beam from before the last change · ${trace.err || 'reading the new one…'}`);
    } else notes.push(trace.err || 'reading the residual stream and the activations of the prompt…');
    // expert nodes: one glowing dot per expert on its plate; size = router probability for the chosen token, bright = picked
    if (data) {
      const np = [], ns = [], nc2 = [];
      routeInfo.forEach(ri => { if (ri.dense) return; for (const nd of ri.nodes) { np.push(nd.pos.x, nd.pos.y, nd.pos.z); ns.push(nd.chosen ? .55 + 2.4 * Math.sqrt(nd.p) : .35); const c = EXP[nd.e % 8].clone().multiplyScalar(nd.chosen ? 1.5 : .22); nc2.push(c.r, c.g, c.b); } });
      const g3 = new THREE.BufferGeometry();
      g3.setAttribute('position', new THREE.Float32BufferAttribute(np, 3)); g3.setAttribute('aS', new THREE.Float32BufferAttribute(ns, 1)); g3.setAttribute('aC', new THREE.Float32BufferAttribute(nc2, 3));
      expertDots = new THREE.Points(g3, new THREE.ShaderMaterial({uniforms: {uPx: {value: Math.min(window.devicePixelRatio || 1, 2)}}, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
        vertexShader: `attribute float aS; attribute vec3 aC; uniform float uPx; varying vec3 vC; void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.); gl_PointSize = aS * 22. * uPx * (60. / -mv.z) + 1.; vC = aC; gl_Position = projectionMatrix * mv; }`,
        fragmentShader: 'varying vec3 vC; void main(){ float a = smoothstep(.5, .12, length(gl_PointCoord - .5)); gl_FragColor = vec4(vC * a, 1.); }'}));
      expertDots.frustumCulled = false; expertDots.renderOrder = 4; expertDots.userData.warp = true; world.add(expertDots);
      legendShow.push(`dots above each plate = the router's real choices for the token ${JSON.stringify(data.tokens[tok])} of "${short(String(mv.prompt), 40)}": a dot per expert on each plate (bigger = higher router probability, dim = not picked), coloured per expert · pick another token under Trace`);
    } else if (anyMoe) notes.push('router dots: reading the router decisions for the prompt…');
    // sparks sliding along the stream: x comes from the clock in the shader
    const M = 520, sp = [], dummy = [];
    for (let i = 0; i < M; i++) { sp.push(r(), (r() - .5) * .5, (r() - .5) * STREAM.z * 1.7); dummy.push(0, 0, 0); }
    const g2 = new THREE.BufferGeometry();
    g2.setAttribute('position', new THREE.Float32BufferAttribute(dummy, 3)); g2.setAttribute('aP', new THREE.Float32BufferAttribute(sp, 3));
    streamFlow = new THREE.Points(g2, new THREE.ShaderMaterial({uniforms: {...FLOW, uSplit: SPLIT, uX0: {value: x0}, uLen: {value: x1 - x0}, uCol: {value: green.clone()}, uPx: {value: Math.min(window.devicePixelRatio || 1, 2)}}, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      vertexShader: `${WARP_GLSL}
        attribute vec3 aP; uniform float uTime, uX0, uLen, uPx; varying float vA;
        void main(){ float s = aP.x; float x = uX0 + mod(uTime * (3. + 7. * fract(s * 9.1)) + s * uLen, uLen); vec3 p = vec3(x, ${STREAM.y.toFixed(2)} + .2 + aP.y, aP.z);
          vec4 mv = modelViewMatrix * vec4(warpP(p), 1.); gl_PointSize = (5.5 * (60. / -mv.z) + 1.5) * uPx; vA = .45 + .55 * sin(uTime * 2. + s * 40.); gl_Position = projectionMatrix * mv; }`,
      fragmentShader: 'uniform vec3 uCol; varying float vA; void main(){ float a = smoothstep(.5, .0, length(gl_PointCoord - .5)); gl_FragColor = vec4(uCol * a * vA * 2.2, 1.); }'}));
    streamFlow.frustumCulled = false; streamFlow.userData.warp = true; world.add(streamFlow);
    const hw = SLAB.d / 2 + .5, hh = SLAB.h + .5;                 // the playhead: a rectangle of light around the current layer's plate
    const fr = new THREE.BufferGeometry().setFromPoints([[0, -.5, -hw], [0, hh, -hw], [0, hh, hw], [0, -.5, hw]].map(a => new THREE.Vector3(...a)));
    playFrame = new THREE.LineLoop(fr, new THREE.LineBasicMaterial({color: new THREE.Color(css('--accent')).multiplyScalar(2.6), fog: false}));
    playFrame.visible = false; world.add(playFrame);
  }
  let playFrame = null;
  function showLegend() {                // what is drawn at this level of detail, then what the overlays added while building
    const model = st.view.level === 'model';
    if (isFile()) {
      const kinds = new Set(layers().flatMap(l => l.modules.map(m => m.kind)));
      return legend.set([{title: 'The blocks of the file', rows: [...(model ? [[SW.mlp, 'Green sheets', 'the repeated blocks (B0, B1, …)']]
        : [['attn', SW.attn, 'Pink plate', 'attention'], ['cross', SW.cross, 'Violet plate', 'cross-attention (reads the prompt or another input)'], ['mlp', SW.mlp, 'Green plate', 'MLP'],
           ['mod', SW.mod, 'Blue-green plate', 'modulation (scales and shifts the block, e.g. by the time step)'], ['other', SW.other, 'Grey plate', 'convolutions and other tensors'],
           ['norm', SW.norm, 'Small beige box', 'norms']].filter(r => kinds.has(r[0])).map(r => r.slice(1))),
        ...(latentAt() >= 0 ? [[SW.vis, 'Gold cube', 'the latent: encoder on one side, decoder on the other']] : [])]}, ...new Set(legendShow)], notes);
    }
    legend.set([{title: 'The blocks', rows: [...(model ? [[SW.mlp, 'Green sheets', dit() ? `the blocks of the ${st.model?.video ? 'video' : 'image'} transformer (L0, L1, …)` : 'the layers of the language model (L0, L1, …)']]
      : [[SW.attn, 'Pink plate', 'the attention of a layer'], [SW.mlp, 'Green plate', 'the MLP of a layer'], [SW.norm, 'Small beige box', 'a norm'], [SW.ring, 'White ring', 'the result is added to the stream here']]),
      ...(visBlocks() ? [[SW.resid, 'Blue sheets', 'the blocks of the vision encoder (V0, V1, …)']] : []), [C.modified, 'Glowing block', 'something on the Stack changes it']]},
      {title: 'Words on this screen', rows: [['Stack', 'your list of temporary edits to the model; every tool can run with it'], ['bypass', 'an edit that skips a part: its input passes straight on'],
        ['use_stack', 'a tool setting: run with the Stack edits (off = the plain model)'], ['DENSE', 'a plain layer: every token uses the same MLP (no experts)'],
        ['Residuals', 'the running list of numbers each layer reads and adds to; the button draws it'], ['See through', 'look inside the blocks: neuron activity, then weights'],
        ['classic UI', 'the same tools as plain forms, without 3D']].map(([t, m]) => [null, t, m])},
      ...[...new Set(legendShow)].filter(e => !model || e.title !== 'In Layer view')], notes);
  }
  function applyLevel() {                // model view = plates + fibres; layer / component view = the detailed blocks + sparks
    const model = st.view.level === 'model';
    detail.forEach(o => { o.visible = !model; }); slabs.forEach(o => { o.visible = model; }); if (trough) trough.visible = !model && !troughOff; modelOnly.forEach(o => { o.visible = model; }); sizeOver(model);
    if (fibres) fibres.visible = model; if (expertDots) expertDots.visible = model; if (streamFlow) streamFlow.visible = !model;
    if (playFrame) playFrame.visible = model && !dit();
    store.sceneExtra?.level(model, st.view.level === 'component' ? bay?.L : null);
    placeResidNote();
    showLegend(); syncPlay();
    startAnim(); requestRender();
  }

  // ---------- playhead: a frame of light that sweeps the layers; the card shows what the model "thinks" at that layer
  let playRaf = 0, playL = 0, playing = false, playSpeed = 1, playTouched = false, playT = 0;
  let preS = null; const vplay = new Map();       // preS: the playhead's image pre-roll on a vision-language model (vision blocks, projector, link) before layer 0; null = not in it
  const playPre = () => visBlocks() && visPts ? visBlocks() + 2 : 0;
  const SPEEDS = [.5, 1, 2, 4];
  let playOpen = null;                   // null = automatic (open while a logit-lens run is drawn); true / false = the Trace button decided
  const playShown = () => !!nL() && !noRun() && (playOpen ?? !!lastItems.find(i => i.kind === 'lens'));
  function syncPlay() {                  // the playhead bar shows while a logit-lens run is drawn, or when "Trace" is on
    const show = playShown();
    playEl.hidden = !show; ctl.querySelector('[data-act=trace]')?.setAttribute('aria-pressed', String(show));
    if (!show && playing) setPlaying(false);
    if (!show && preS != null) { preS = null; visPlay(); }
    if (show) showPlay(false);
  }
  function playLines() {                                     // [{layer: idx, bars: [[label, p]]}] from the newest logit-lens run, if any
    const it = lastItems.find(i => i.kind === 'lens' && !i.other && i.data?.last_top);
    return it ? {name: short((it.data.prompt || it.label || '').replace(/\s+/g, ' ').trim(), 34), top: it.data.last_top} : null;
  }
  function showPlay(move = true) {
    const n = nL(); if (!n) return;
    const L = Math.max(0, Math.min(n - 1, Math.round(playL))), lay = layers()[L], moe = lay?.modules.some(m => m.moe);
    spScrub.max = String(n - 1); spScrub.value = String(L);
    spRead.textContent = `L${L}/${n - 1}`;
    playEl.querySelector('[data-p=toggle]').textContent = playing ? '⏸' : '▶';
    playEl.querySelector('[data-p=speed]').textContent = playSpeed + '×';
    const lens = playLines(), top = lens?.top[L]?.slice(0, 5), ri = routeInfo[L], md = st.moe.data, esc = x => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
    const tags = layerItems(lay?.modules || []).filter(m => m.kind !== 'norm').map(m => m.name === PLE ? 'per-layer input' : m.name.replace(/^.*\./, '')).slice(0, 4).join(' · ');
    const routing = md && ri && !ri.dense ? `<div class="sp-sub">router at this layer · token ${routeTok} ${esc(JSON.stringify(md.tokens[routeTok] ?? ''))}</div>` +
        [...ri.nodes].sort((a, b) => b.p - a.p).slice(0, 6).map(nd => `<div class="sp-bars"><span class="sp-tok" style="color:${EXPERT_COLORS[nd.e % 8]}">E${nd.e}${nd.chosen ? ' ✓' : ''}</span><i style="--w:${Math.max(2, nd.p * 100).toFixed(1)}%;background:${EXPERT_COLORS[nd.e % 8]};opacity:${nd.chosen ? 1 : .35}"></i><em>${(nd.p * 100).toFixed(nd.p < .1 ? 1 : 0)}%</em></div>`).join('') +
        `<div class="sp-sub" style="margin-top:6px">follow another token (the fibres redraw)</div><div class="sp-tks">${md.tokens.map((t, i) => `<button type="button" class="sp-tk${i === routeTok ? ' on' : ''}" data-tk="${i}">${esc(JSON.stringify(t).slice(1, -1) || '␣')}</button>`).join('')}</div>` : '';
    spCard.innerHTML = `<div class="sp-h"><b>Layer ${L}</b><span class="sp-tag hint ${moe ? 'moe' : ''}" title="${moe ? 'Mixture of experts: a router sends each token to a few of several MLPs' : 'Dense: every token goes through the same MLP (no experts, no router)'}">${moe ? 'mixture of experts' : 'dense'}</span>${edits[L] ? '<span class="sp-tag ed">edited</span>' : ''}</div>` + (residInfo(L).length ? `<div class="sp-sub hint" title="How much this layer changed the direction of the running state (0% = not at all); size = how large that state is here; a few huge dimensions are left out">residual stream · ${residInfo(L).join(' · ')}</div>` : '') + routing +
      (top ? `<div class="sp-sub">would predict next (logit lens${lens.name ? ' · “' + lens.name.replace(/</g, '&lt;') + '”' : ''})</div>` +
        top.map(([tk, p]) => `<div class="sp-bars"><span class="sp-tok">${JSON.stringify(tk).replace(/</g, '&lt;')}</span><i style="--w:${Math.max(2, p * 100).toFixed(1)}%"></i><em>${(p * 100).toFixed(p < .1 ? 1 : 0)}%</em></div>`).join('')
        : `<div class="sp-sub">${tags.replace(/</g, '&lt;') || 'layer'}</div>`);
    const row = playEl.querySelector('.sp-lens'); row.hidden = !!top;
    row.firstChild.textContent = `Trace plays the prompt “${short(String(st.moe.prompt || ''), 60)}”. To see the predicted words here:`;
    placeFrame(L); glowAt();
    if (move && st.view.level === 'layer' && (L < st.view.first || L > st.view.first + st.view.span - 1)) setView({first: Math.min(L, Math.max(0, n - st.view.span))});
    requestRender();
  }
  function placeFrame(L) {
    if (!playFrame) return;
    if (st.view.level === 'model') { playFrame.position.set(slabs[L]?.position.x ?? L * P, 0, 0); playFrame.scale.set(1, 1, 1); playFrame.visible = true; return; }
    const bb = new THREE.Box3(); let any = false;
    for (const m of pick) if (m.visible && m.userData.oid?.startsWith(`mod:${L}:`)) { bb.expandByObject(m); any = true; }
    if (!any) { playFrame.visible = false; return; }
    const hw = SLAB.d / 2 + .5, hh = SLAB.h + .5, zc = (bb.min.z + bb.max.z) / 2;
    playFrame.position.set((bb.min.x + bb.max.x) / 2, 0, zc);
    playFrame.scale.set(1, Math.max(.2, (bb.max.y + 1) / hh), Math.max(.2, (bb.max.z - bb.min.z + 2) / (2 * hw)));
    playFrame.visible = true;
  }
  function glowAt() {                    // the playhead lights the plates (model view) or the blocks of its layer (layer / component view)
    if (!playTouched) return;
    const f = d => 1 + (st.view.level === 'model' ? 5 : 1.6) * Math.exp(-d * d / 1.8), pl = preS != null ? -99 : playL;       // in the image pre-roll no decoder layer is lit
    if (st.view.level === 'model') slabs.forEach((m, i) => { m.material.emissiveIntensity = f(i - pl); });
    else for (const m of pick) { const o = m.userData.oid; if (m.userData.edges && o?.startsWith('mod:') && m.material.emissive) m.material.emissiveIntensity = f(+o.split(':')[1] - pl); }
    visPlay();
  }
  function visPlay() {
    if (preS == null && !vplay.size) return;
    const on = preS != null && playPre() > 0, want = new Map();
    if (on) {
      visGlow(preS, want); if (playFrame) playFrame.visible = false;
      const i = Math.floor(preS), V = visBlocks(); spRead.textContent = i < V ? `image · V${i}/${V - 1}` : i === V ? 'image · projector' : 'image → LM';
    } else if (!glowTimer) pulses.forEach(g => { g.visible = false; });
    for (const [m, v] of vplay) if (!want.has(m)) { if (m.material) m.material.emissiveIntensity = v; vplay.delete(m); }
    for (const [m, b] of want) { if (!vplay.has(m)) vplay.set(m, m.material.emissiveIntensity); m.material.emissiveIntensity = vplay.get(m) + b; }
  }
  function playTick(now) {
    playRaf = 0; if (!playing) return;
    if (!nL()) { setPlaying(false); return; }
    const dt = Math.min(.1, (now - playT) / 1000); playT = now;
    const n = nL();
    if (preS != null) {                                       // the image pre-roll: vision blocks in order, then the projector and its tube, then layer 0
      preS += dt * Math.max(3, playPre() / 2.2) * playSpeed;
      if (preS >= playPre()) { preS = null; playL = 0; showPlay(); } else { glowAt(); requestRender(); }
      playRaf = requestAnimationFrame(playTick); return;
    }
    playL += dt * 3 * playSpeed; if (playL > n - 1 + .49) { playL = 0; if (playPre()) preS = 0; }
    if (preS != null) { glowAt(); requestRender(); } else if (Math.round(playL) !== +spScrub.value) showPlay(); else { placeFrame(Math.round(playL)); glowAt(); requestRender(); }
    playRaf = requestAnimationFrame(playTick);
  }
  function setPlaying(on) {
    if (on && (reduced.matches || !nL())) on = false;
    if (on && !playing && preS == null && Math.round(playL) === 0 && playPre()) preS = 0;
    playing = on; playTouched = playTouched || on; playT = performance.now(); showPlay(false); cancelAnimationFrame(playRaf); playRaf = on ? requestAnimationFrame(playTick) : 0;
  }
  function holdTrace(L) {               // the user clicked somewhere while Trace was playing: it stops, the camera stays with the click, the card names layer L
    if (!playing) return;
    setPlaying(false); userCam();
    if (L != null) { preS = null; playL = Math.max(0, Math.min(nL() - 1, L)); showPlay(false); }
  }
  playEl.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return; const a = b.dataset.p, n = nL();
    if (a === 'toggle') setPlaying(!playing);
    else if (a === 'lens') store.emit('openTool', {name: 'logit_lens', inputs: {prompt: st.moe.prompt}});
    else if (a === 'speed') { playSpeed = SPEEDS[(SPEEDS.indexOf(playSpeed) + 1) % SPEEDS.length]; showPlay(false); }
    else { playTouched = true; preS = null; playL = Math.max(0, Math.min(n - 1, Math.round(playL) + (a === 'next' ? 1 : -1))); showPlay(); }
  });
  spCard.addEventListener('click', e => {
    const b = e.target.closest('[data-tk]'); if (!b) return;
    st.moe.tok = +b.dataset.tk; store.emit('moe', st.moe);
  });
  spScrub.addEventListener('input', () => { playTouched = true; preS = null; playL = +spScrub.value; showPlay(); });
  document.addEventListener('keydown', e => {                // Space plays when nothing editable has focus
    if (e.code !== 'Space' || e.repeat || e.defaultPrevented || e.target.closest('input,textarea,select,button,a,[tabindex],[contenteditable],.insp,[role=dialog],.dialog-back') || playEl.hidden || document.querySelector('.dialog-back')) return;
    e.preventDefault(); setPlaying(!playing);
  });

  // ---------- in-place edits (stack + active LoRAs): per layer badges, tray colour, component colour
  let edits = {};
  let visEdits = {};                       // vision block K | 'proj' -> {badges, hl: {blk | module name | module.child: [{cls, off}]}} (the same record as `edits`, for the vision encoder)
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
    visEdits = {};
    const vs = st.structure?.vision, nVis = visBlocks();
    const visItem = iv => {                // an item on the vision encoder / projector: marks its block and says so, so it never lights a language-model layer of the same number
      if (!vs) return false;
      const mp = iv.params?.module || '', cls = editClass(iv), off = !iv.enabled, site = iv.site || '', lp = vs.layers_path, pj = vs.projector?.name;
      const put = (k, keys) => { const e = visEdits[k] ??= {badges: [], hl: {}}; e.badges.push({text: ivText(iv), cls, off, oid: `iv:${iv.id}`}); for (const key of ['blk', ...keys]) (e.hl[key] ??= []).push({cls, off}); };
      if (iv.kind === 'weight_edit' || iv.kind === 'weight_mask') {
        const m = lp && mp.startsWith(`${lp}.`) ? /^(\d+)\.(.+)$/.exec(mp.slice(lp.length + 1)) : null;
        if (m) { const K = +m[1], rel = m[2], vm = (vs.modules || []).find(x => rel === x.name || rel.startsWith(`${x.name}.`)); if (K >= 0 && K < nVis) put(K, [...(vm ? [vm.name] : []), rel]); return true; }
        if (pj && (mp === pj || mp.startsWith(`${pj}.`))) { put('proj', []); return true; }
        return /vision|visual|siglip|clip|image_encoder/i.test(mp.replace(/\.\d+\..*$/, ''));       // other weights of the vision tower (embeddings, final norm): no block to light
      }
      if (site === 'proj_out') { put('proj', []); return true; }
      if (!site.startsWith('vis_')) return false;
      const kind = /attn/.test(site) ? 'attn' : /mlp/.test(site) ? 'mlp' : null, vm = kind && (vs.modules || []).find(x => x.kind === kind);
      const vh = site === 'vis_attn_heads' && (vs.head_dim || (vs.d && visHeads(vs) ? vs.d / visHeads(vs) : 0)), hs = vh ? [...new Set((iv.params?.dims || []).map(d => `head:${Math.floor(d / vh)}`))] : [];      // the heads the edited values belong to
      for (const K of [].concat(iv.layer)) if (K >= 0 && K < nVis) put(K, [...(vm ? [vm.name] : []), ...hs]);
      return true;
    };
    for (const iv of st.stack) {
      if (iv.part || visItem(iv)) continue;                           // the text encoder's and the VAE's own edits are drawn by parts.js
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
      if (iv.kind === 'expert_scale') {        // one expert's neurons: the layer, its MoE box and that expert's box
        const L = +iv.layer, cls = editClass(iv), off = !iv.enabled;
        if (layout[L]) { at(L).badges.push({text: ivText(iv), cls, off, oid: `iv:${iv.id}`}); moeMark(L, false, [+iv.params?.expert], cls, off); }
        continue;
      }
      for (const L of [].concat(iv.layer)) {
      if (!layout[L]) continue;
      const cls = editClass(iv), off = !iv.enabled, site = iv.site || 'resid_post';
      at(L).badges.push({text: ivText(iv), cls, off, oid: `iv:${iv.id}`});
      const twoAttn = st.structure?.model?.cross;                  // a video block: attn1 is the video on itself, attn2 reads the prompt
      hl(L, site === 'cross_out' ? 'attn2' : /^attn/.test(site) ? (twoAttn ? 'attn1' : 'attn') : /^mlp/.test(site) ? 'mlp' : 'resid', cls, off);
      if (iv.kind === 'ablate_heads') at(L).heads.push(...headsOf(iv));
      else if (iv.site === 'attn_heads' && iv.params?.dims?.length && st.structure?.head_dim) at(L).heads.push(...new Set(iv.params.dims.map(d => `H${Math.floor(d / st.structure.head_dim)}`)));
      }
    }
    for (const p of pendingTrainings()) patched(p.spec, 'modified', true, {text: `${p.state}: ${p.spec}`.slice(0, 48), oid: undefined});
    for (const lo of st.activeLoras || []) {
      const a = artById(typeof lo === 'object' ? lo.id : lo); if (!a) continue;
      const m = a.meta || {}, want = (m.modules?.length ? m.modules : (m.kinds || []).map(k => LORA_KIND[k] || k)).map(String);
      const s = (st.loraState || []).find(x => x.id === a.id), off = s?.enabled === false;
      const tail = off ? ' · off' : s && s.strength !== 1 ? ` ×${+s.strength.toPrecision(3)}` : '';
      for (const L of m.layers || []) {
        if (!layout[L]) continue;
        at(L).badges.push({text: `LoRA #${a.id}${tail}`, cls: 'modified', off, oid: `art:${a.id}`, lora: true});
        for (const mod of layers()[L].modules) for (const c of [mod, ...(mod.children || [])])
          // `want` holds full module paths ("model.layers.3.mlp.down_proj") or, without them, leaf names
          if (want.some(w => c.name === w || c.name.split('.').pop() === w || w.endsWith(`.${L}.${c.name}`))) { hl(L, mod.kind, 'modified', off); hl(L, c.name, 'modified', off); }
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
    b.userData.hl = new THREE.Color(C[h.cls]); b.userData.edges.material.color.set(C[h.cls]);
    if (!h.off) b.material.emissive.set(C[h.cls]).multiplyScalar(.28);
  };
  const pickCls = list => { const on = list?.find(x => !x.off) ?? list?.[0]; return on && {cls: on.cls, off: on.off}; };
  function paintEdits() {
    for (const [L, e] of Object.entries(edits)) {
      const lay = layout[L], {cls, off} = e, whole = !!e.hl.resid;        // tint the whole layer only when the residual stream itself is edited
      const tray = new THREE.Mesh(new THREE.PlaneGeometry(lay.x1 - lay.x0 - .6, STREAM.z * 2 + 4), new THREE.MeshBasicMaterial({color: C[cls], transparent: true, opacity: !whole ? 0 : off ? .05 : .16, depthWrite: false}));
      tray.rotation.x = -Math.PI / 2; tray.position.set((lay.x0 + lay.x1) / 2, .02, 0); tray.userData = {oid: `resid:${L}`}; world.add(tray); pick.push(tray);
      const outline = new THREE.LineLoop(new THREE.EdgesGeometry(new THREE.PlaneGeometry(lay.x1 - lay.x0 - .6, STREAM.z * 2 + 4)), off
        ? new THREE.LineDashedMaterial({color: C[cls], dashSize: .5, gapSize: .4}) : new THREE.LineBasicMaterial({color: C[cls]}));
      outline.rotation.x = -Math.PI / 2; outline.position.copy(tray.position); outline.position.y = .04; outline.computeLineDistances(); if (whole) world.add(outline);
      const r = pickCls(e.hl.resid);
      if (r) box((lay.x0 + lay.x1) / 2, STREAM.y - .02, 0, lay.x1 - lay.x0 - .2, .14, STREAM.z * 2 + .2, C[r.cls], {}).material.setValues({transparent: true, opacity: r.off ? .25 : .75});
      for (const m of Object.values(lay.mods)) {
        const h = pickCls(e.hl[m.m.name] || (m.kind === 'group' ? m.m.children.flatMap(c => e.hl[c.name] || []) : e.hl[m.kind])); if (!h?.cls) continue;
        const mesh = pick.find(o => o.userData.oid === `mod:${L}:${m.m.name}`); if (!mesh) continue;
        mesh.userData.hl = new THREE.Color(C[h.cls]);
        mesh.userData.edges.material.color.set(C[h.cls]);
        if (!h.off) mesh.material.emissive.set(C[h.cls]).multiplyScalar(.28);
      }
      if (e.heads.length) { const a = modOf(L, 'attn'); if (a) label(new THREE.Vector3((a.x0 + a.x1) / 2, STREAM.y + a.dim.h, 0), [...new Set(e.heads)].join(' '), {cls: 'heads cl-ablate', dy: -22, when: lv => lv !== 'model' && !(bay?.L === +L && bay.mod === a.m.name)}); }
      // Stack items always; LoRAs: switched-off ones only on the opened layer, several switched-on ones counted in one badge elsewhere
      const items = e.badges.filter(b => !b.lora), on = e.badges.filter(b => b.lora && !b.off), offs = e.badges.filter(b => b.lora && b.off);
      const opened = lv => lv === 'component' && st.view.focus?.layer === +L, shown = lv => lv !== 'model';   // asked every frame, so it follows the focus
      const badge = (b, i, when) => label(new THREE.Vector3((lay.x0 + lay.x1) / 2, STREAM.y + 7.4, 0), b.text, {oid: b.oid, aria: /^bypass/.test(b.text) ? `${b.text}: this part is skipped, its input passes straight on` : b.text, cls: `badge cl-${b.cls}${b.off ? ' off' : ''}`, dy: -i * 28, when});
      items.forEach((b, i) => badge(b, i, shown));
      on.forEach((b, i) => badge(b, items.length + i, on.length > 1 ? opened : shown));
      if (on.length > 1) badge({text: `${on.length} LoRAs`, cls: 'modified'}, items.length, lv => shown(lv) && !opened(lv));
      offs.forEach((b, i) => badge(b, items.length + on.length + i, opened));
    }
  }

  // ---------- external modules: lane in front (main model) + ghost columns behind (other models/conditions)
  const graphs = {};                       // graph id -> loaded json | 'loading' | {error}
  const anchorOk = s => s.vis ? !!visPts && (s.site === 'proj_out' || (s.layer >= 0 && s.layer < visBlocks())) : !!layout[s.layer];
  function externals() {
    const shown = allArts().filter(a => SHOWN_TYPES.includes(a.type) && st.shown.has(a.id));
    const used = new Set(st.stack.map(iv => iv.params?.sae ?? iv.params?.transcoder).filter(x => x != null).map(Number));
    for (const a of allArts()) if (used.has(a.id) && !shown.includes(a)) shown.push(a);
    return shown.map(a => ({a, src: sourcesOf(a)})).filter(x => x.src.length && x.src.every(anchorOk));
  }
  function buildExternals(ext) {
    const rotConds = rotOverlays().flatMap(o => { const c = artById(o.id)?.meta || {}; return [c.model_a, c.model_b]; }).map(rotCond).filter(c => c);
    const conds = [...new Set([...ext.flatMap(x => x.src.map(s => s.cond)).filter(c => !MAIN.has(c)), ...rotConds])];
    const colZ = c => MAIN.has(c) ? 0 : GHOST_Z * (conds.indexOf(c) + 1);
    conds.forEach(c => buildArch(colZ(c), true, `${condName(c)} — second model, drawn for the crosscoder`));
    ghostZ = conds.length ? colZ(conds.at(-1)) : 0;
    const named = new Set();
    for (const {src} of ext) for (const s of src) {
      if (s.vis) continue;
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
      let z, yv = 0;
      if (crossModel) z = (Math.min(...zs) + Math.max(...zs)) / 2;
      else { const key = Math.round(cx / P); slots[key] = (slots[key] ?? -1) + 1; const onVis = src.every(s => s.vis); z = (onVis ? VIS.z + VIS.d / 2 + 7 : LANE_Z) + slots[key] * SLOT_Z; if (onVis) yv = slots[key] * 3.4; }   // vision-site coders sit in front of the vision column, and stack upwards as well (two on one block: the labels would overlap seen from the front)
      const title = `${a.type} #${a.id}`, y0 = crossModel ? 7 : yv;
      const vae = a.type === 'vae', same = vae && src[0].layer === src[1].layer && src[0].site === src[1].site;
      if (vae) for (const [dx, w, h, d] of VAE_PARTS) box(cx + dx, y0 + (2.2 - h) / 2, z, w, h, d, VAE_COLOR, {oid, aria: `${title} ${a.name}`});
      else box(cx, y0, z, a.type === 'clt' ? Math.max(4.6, Math.max(...xs) - Math.min(...xs)) : a.type === 'crosscoder' ? 4.6 : 3.8, 2.2, 2.4, C.ext, {oid, aria: `${title} ${a.name}`});
      label(new THREE.Vector3(cx, y0 + 2.4, z), `${title} · ${short(a.name, 22)}`, {oid, cls: `ext ext-${a.type}`, aria: `${title} ${a.name}`});
      if (a.type === 'clt') { buildCLTWires(a, src, z, y0, oid); continue; }
      src.forEach((s, i) => {
        const sp = sitePoint(s.layer, s.site, colZ(s.cond)), bp = new THREE.Vector3(cx + (i - (src.length - 1) / 2) * (vae ? 3 : 1.2), y0 + 1.1, z + (sp.z > z ? 1.2 : -1.2));
        const out = s.dir === 'out';
        if (same) sp.x += (i - .5) * 1.2;                  // same point in and out: two lines, not one over the other
        tube(arc(out ? bp : sp, out ? sp : bp, 2.2), out ? C.accent : C.mixed, .08);
        const mid = sp.clone().lerp(bp, .3); mid.y += 1.2;
        label(mid, out ? `writes ${s.site}` : `${a.type === 'crosscoder' ? `L${s.layer} ` : 'reads '}${s.site}${s.cond && !MAIN.has(s.cond) || crossModel ? '' : s.cond ? ' · ' + s.cond : ''}`, {cls: 'wire', dy: -i * 18, when: lv => lv !== 'model'});
      });
      if (src.some(s => s.dir)) legendText.push('grey tube = reads from the model · cyan tube = writes back');
      if (vae) legendText.push(VAE_LEGEND);
      if (a.type === 'crosscoder') buildCCFeatures(a, src, colZ, y0 + 2.2);
    }
    // graphs: a lane of their own in front of every coder block (they used to share the first lane and get cut through)
    let gz = LANE_Z + (Math.max(-1, ...Object.values(slots)) + 1) * SLOT_Z;
    let vgz = VIS.z + VIS.d / 2 + 7 + (Math.max(-1, ...Object.entries(slots).filter(([k]) => +k * P < 0).map(([, v]) => v)) + 1) * SLOT_Z;   // graphs between vision blocks: their own lane in front of the vision column
    for (const [a, src] of later) { if (src.every(s => s.vis)) vgz = buildGraph(a, src, vgz); else gz = buildGraph(a, src, gz); }
    frontZ = Math.max(frontZ, gz, vgz);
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
  const TRAJ_Y = 9, TRAJ_S = 3, LENS_H = 6, BAND_GAP = 1;
  let trajY = TRAJ_Y;                       // centre of the trajectory band in this build: clear of the layer plates and of an opened block
  // text trajectory scale: 'one' = one scale for all layers of a run (true sizes), 'layer' = each layer blown up to its own spread
  const TRAJ_SCALE_KEY = 'wb.ui.trajscale';
  let trajScale = 'one';
  try { if (localStorage.getItem(TRAJ_SCALE_KEY) === 'layer') trajScale = 'layer'; } catch { /* storage blocked */ }
  const artCache = {};                      // saved trajectory set / rotation id -> json | 'loading' | {error}
  let lastItems = [];                       // what the last build drew: [{ov, kind, color, ...}] (overlay list chips)
  function fetchArt(id, path) {
    if (artCache[id] === undefined) { artCache[id] = 'loading'; api(`/api/artifacts/${id}/${path}`).then(j => { artCache[id] = j; arrived(); }).catch(e => { artCache[id] = {error: e.message}; build(); }); }
    return artCache[id];
  }
  const arrived = () => { const before = overTop; build(); if (overTop !== before) keepHome(); };      // drawn data came in: the home framing grows with the bands
  const otherModel = d => d?.model && st.model?.source && d.model !== st.model.source ? d.model : '';      // the model a run was made on, when it is not the loaded one
  function overlayItems() {
    const out = [];
    for (const ov of st.overlays) {
      if (ov.kind === 'run') {
        const d = runCache[ov.id];
        if (d === undefined) { runCache[ov.id] = 'loading'; api(`/api/runs/${ov.id}`).then(x => { runCache[ov.id] = x; arrived(); }).catch(e => { runCache[ov.id] = {}; if (/404|not found|KeyError/i.test(String(e.message))) store.overlayRemove('run', ov.id); else build(); }); continue; }
        if (d === 'loading' || !d.tool) continue;
        if (otherModel(d)) { if (ov.offFor !== st.model.source) { ov.offFor = st.model.source; ov.hidden = true; } }      // runs of another model start hidden; the eye button shows them (to compare two models)
        else if (ov.offFor) { delete ov.offFor; ov.hidden = false; }                                                 // its own model is back
        if (ov.hidden) continue;
        const kind = d.tool === 'layer_trajectory_3d' ? 'traj' : d.tool === 'patch_trajectory' ? 'patch' : d.tool === 'logit_lens' ? 'lens' : null;
        const n = d.result?.data?.last_top?.length ?? d.result?.data?.layers;
        const misfit = kind === 'patch' ? !d.result?.data?.paths || !patchFits(d.result.data) : n !== nL();
        if (kind && !(otherModel(d) && misfit)) out.push({ov, kind, data: d.result?.data, other: otherModel(d), label: `run #${ov.id}`, key: `r${ov.id}`});      // a run of a model with another number of layers has no place above this one
      } else if (!ov.hidden && artById(ov.id)?.type === 'trajectory') {
        const j = fetchArt(ov.id, 'trajectory');
        if (j && j !== 'loading' && !j.error) j.items.forEach((it, i) => out.push({ov, kind: it.kind, data: it.data, saved: true, label: `set #${ov.id}`, key: `a${ov.id}.${i}`}));
      }
    }
    return out;
  }
  function buildTraj(it) {
    const {data, label: src} = it;
    if (!data?.paths) { notes.push(`trajectory ${src} was recorded before 3D paths existed: open it and press Replay to draw it here`); return; }
    // centre every layer on the mean of all paths there: the drift all prompts share (PC1 is mostly norm growth) is already
    // the x axis, so what is left is how the prompts differ at that layer
    // a picture model's path goes through the layers named in its ticks ('L3'), or through denoising steps spread over the model's width
    const steps = data.along === 'steps', pic = !!data.picture;
    const L = pic ? data.layers : Math.min(data.layers, nL()), where = l => pic ? +String(data.ticks[l]).slice(1) : l, mean = Array.from({length: L}, (_, l) => [0, 1].map(i => data.paths.reduce((a, p) => a + p.pcs[l][i], 0) / data.paths.length));
    const rel = data.paths.map(p => p.pcs.slice(0, L).map((c, l) => [c[0] - mean[l][0], c[1] - mean[l][1]]));
    // the spread between prompts grows ~100x from early to late layers. 'one' divides every layer by the largest spread, so early
    // layers where the prompts are nearly the same lie together; 'layer' divides each layer by its own spread (arrangement, not size)
    const spread = Array.from({length: L}, (_, l) => Math.max(1e-9, ...rel.map(r => Math.max(Math.abs(r[l][0]), Math.abs(r[l][1])))));
    const perLayer = trajScale === 'layer', widest = Math.max(...spread), unit = l => perLayer ? spread[l] : widest;
    const px = l => { if (!steps) return sitePoint(Math.min(where(l), nL() - 1), 'resid_post').x; const a = sitePoint(0, 'resid_post').x; return a + (sitePoint(nL() - 1, 'resid_post').x - a) * l / Math.max(1, L - 1); };
    const tick = l => pic ? data.ticks[l] : `L${l}`;
    const at = (l, c) => new THREE.Vector3(px(l), trajY + c[0] / unit(l) * TRAJ_S, c[1] / unit(l) * TRAJ_S);
    it.color = data.colors?.[0] ?? C.accent;
    const ev = (data.explained_variance || []).map(x => `${(x * 100).toFixed(0)}%`);
    it.lines = [];
    data.paths.forEach((p, k) => {
      const fk = `${it.key}#${k}`, col = data.colors?.[p.prompt % data.colors.length] ?? C.accent, dim = focusSel != null && focusSel !== fk, lit = focusSel === fk;
      const pts = rel[k].map((c, l) => at(l, c)), name = data.prompts[p.prompt] + (p.stack ? ' [stack]' : '');
      const t = overTube(pts, col, lit ? .16 : p.stack ? .05 : .09, {opacity: dim ? .12 : p.stack ? .55 : .95});
      const hitT = tube(pts, col, .45, {opacity: 0});              // invisible fat twin: thin lines are hard to click
      hitT.material.depthWrite = false; hitT.userData = {focus: fk, aria: `"${short(name, 40)}" — click to focus this path`}; pick.push(hitT);
      t.userData = {focus: fk};
      pts.forEach((q, l) => {
        const s = new THREE.Mesh(new THREE.SphereGeometry(lit ? .26 : .18, 10, 8), new THREE.MeshBasicMaterial({color: col, transparent: dim, opacity: dim ? .12 : 1}));
        s.position.copy(q); world.add(s); pick.push(s); overThick.push(s);
        const lens = p.lens?.[l]?.map(x => JSON.stringify(x)).join(', ');
        s.userData = {focus: fk, aria: `"${short(name, 40)}" · ${tick(l)} (prompt spread here ${spread[l].toFixed(1)}, ${perLayer ? 'drawn blown up to this layer\'s own spread' : 'drawn on one scale for all layers'}) · PC1 ${p.pcs[l][0].toFixed(1)}, PC2 ${p.pcs[l][1].toFixed(1)}, PC3 ${p.pcs[l][2].toFixed(1)}${lens ? ` · would predict ${lens}` : ''} — click to focus this path`};
        if (lit && p.lens?.[l]) label(q, short(p.lens[l][0].trim() || '␣', 10), {cls: 'trajtok', dy: -6, when: lv => lv !== 'model'});
      });
      // direct label at the end (identity is never colour alone); text in text ink, a colour chip carries the series
      it.lines.push({fk, name, col});
      if (lit || (data.paths.length === 1 && lastItems.filter(i => i.kind !== 'rot').length === 1)) {      // end labels collide at full zoom: only the focused line (or a lone line) gets one; the overlay list is the legend
        const n = label(pts.at(-1), short(name, 28), {cls: 'trajlbl', dy: -8}); n.style.setProperty('--chip', col);
      }
      if (steps && !k) for (const l of [0, L - 1]) label(new THREE.Vector3(px(l), trajY - TRAJ_S, 0), tick(l), {cls: 'wire', when: lv => lv !== 'model'});
    });
    legendShow.push(pic ? `trajectories (${src}): one place of the picture through the ${steps ? 'denoising steps at one layer (left = first step)' : 'layers at one step'} · height = PC1 (${ev[0] ?? '?'}), depth = PC2 (${ev[1] ?? '?'}), each ${steps ? 'step' : 'layer'} centred on the mean of all prompts · click a path to focus it · dashed list entries ran with the stack`
      : `trajectories (${src}): height = PC1 (${ev[0] ?? '?'}), depth = PC2 (${ev[1] ?? '?'}) of a joint PCA of the last token's residual, each layer centred on the mean of all prompts and ${perLayer ? 'blown up to its own spread (so: how the prompts are arranged, not the size of the gap' : 'drawn on one scale for all layers (so: true sizes; early layers where the prompts are nearly the same lie together'}; the spread is ${(spread.at(-1) / spread[0]).toFixed(0)}x as large at L${L - 1} as at L0) · ` +
      `hover a point for what the model would predict at that layer · click a path to focus it (its top prediction shows at every layer) · thin = with the stack`);
  }
  // ---------- patch trajectories (tool patch_trajectory): one image patch through the vision blocks, then its image token through the language
  // model. The vision half floats above the vision blocks, the language half in the text trajectory band; no line joins them (two PCAs, a gap at
  // the projector). Levels are already normalised per block, so each half has ONE scale and heights compare across layers.
  let visTop = 0;                           // highest y of the vision half (framing)
  const patchFits = d => visBlocks() > 0 && d.vis_levels?.length === visBlocks() + 1 && (!d.lm_layers?.length || d.lm_layers.length === nL());
  const imageNow = () => st.model?.image_version ?? st.structure?.vision?.image_version ?? 0;
  const samePicture = it => !!imgGeo && it.data.image === st.model?.image && (it.saved || it.data.image_version === imageNow());
  function buildPatch(it) {
    const {data, label: src} = it;
    if (!visPts || !data?.paths?.length || !patchFits(data)) { notes.push(`patch trajectories (${src}) do not fit this model: not drawn`); return; }
    const colorOf = p => data.colors?.[p.patch % data.colors.length] ?? C.accent;
    const scaleOf = side => TRAJ_S / Math.max(1e-9, ...data.paths.flatMap(p => (p[side] || []).flatMap(c => [Math.abs(c[0]), Math.abs(c[1])])));
    const sv = scaleOf('vis'), sl = scaleOf('lm');
    const visY = Math.max(VIS.y + VIS.h / 2, visOpenBox?.max.y ?? 0) + TRAJ_S + .6;          // above the slab tops (and an opened block)
    const visX = k => k ? visPts.blocks[k - 1] : visPts.blocks[0] - VIS.pitch * .75;          // level 0 = the embeddings, before V0
    visTop = Math.max(visTop, visY + TRAJ_S);
    it.color = colorOf(data.paths[0]);
    it.lines = [];
    data.paths.forEach((p, k) => {
      const fk = `${it.key}#${k}`, col = colorOf(p), dim = focusSel != null && focusSel !== fk, lit = focusSel === fk, name = `patch ${p.name}${p.stack ? ' [stack]' : ''}`;
      const half = (pts, tip, word) => {
        if (pts.length > 1) {
          const t = overTube(pts, col, lit ? .16 : p.stack ? .05 : .09, {opacity: dim ? .12 : p.stack ? .55 : .95}); t.userData = {focus: fk};
          const hitT = tube(pts, col, .45, {opacity: 0}); hitT.material.depthWrite = false; hitT.userData = {focus: fk, aria: `${name} — click to focus this path`}; pick.push(hitT);
        }
        pts.forEach((q, l) => {
          const s = new THREE.Mesh(new THREE.SphereGeometry(lit ? .26 : .18, 10, 8), new THREE.MeshBasicMaterial({color: col, transparent: dim, opacity: dim ? .12 : 1}));
          s.position.copy(q); world.add(s); pick.push(s); overThick.push(s);
          s.userData = {focus: fk, aria: `${name} · ${tip(l)} — click to focus this path`};
          if (lit && word?.(l)) label(q, short(word(l).trim() || '␣', 10), {cls: 'trajtok', dy: -6, when: lv => lv !== 'model'});
        });
      };
      const vis = p.vis.map((c, i) => new THREE.Vector3(visX(i), visY + c[0] * sv, VIS.z + c[1] * sv));
      half(vis, i => `${data.vis_levels[i]} · PC1 ${p.vis[i][0].toFixed(2)}, PC2 ${p.vis[i][1].toFixed(2)}, PC3 ${p.vis[i][2].toFixed(2)}`);
      const lm = (p.lm || []).map((c, l) => new THREE.Vector3(sitePoint(l, 'resid_post').x, trajY + c[0] * sl, c[1] * sl));
      half(lm, l => `L${l} at its image token · PC1 ${p.lm[l][0].toFixed(2)}, PC2 ${p.lm[l][1].toFixed(2)}, PC3 ${p.lm[l][2].toFixed(2)}${p.lens?.[l] ? ` · reads ${p.lens[l].map(x => JSON.stringify(x)).join(', ')}` : ''}`, l => p.lens?.[l]?.[0]);
      it.lines.push({fk, name, col});
      if (lit || (data.paths.length === 1 && lastItems.filter(i => i.kind !== 'rot').length === 1)) {
        const n = label((lm.length ? lm : vis).at(-1), short(name, 28), {cls: 'trajlbl', dy: -8}); n.style.setProperty('--chip', col);
      }
    });
    if (samePicture(it)) outlinePatches(it, colorOf);
    const pct = e => (e || []).map(x => `${(x * 100).toFixed(0)}%`).join(', ');
    legendShow.push(`patch trajectories (${src}): each path is one patch of the picture (outlined there in the same colour): above the vision blocks its vector after every block (PC ${pct(data.ev_vis)})` +
      `${data.lm_layers.length ? `, above the layers its image token after every layer (PC ${pct(data.ev_lm)})` : ''}. Height = PC1, depth = PC2, measured from the average patch of each block in units of the patches' spread, so heights compare across blocks. ` +
      `The two halves have their own axes, hence the gap at the projector · click a path to focus it (its top words show) · thin = with the stack`);
  }
  function outlinePatches(it, colorOf) {               // one square per path's patch (or box) on the picture plane, in the path's colour
    const [R, Cc] = it.data.grid, grp = new THREE.Group(), seen = new Set();
    it.data.paths.forEach((p, k) => {
      if (seen.has(p.patch)) return; seen.add(p.patch);
      const rs = p.patches.map(x => x[0]), cs = p.patches.map(x => x[1]);
      const xa = imgGeo.x + Math.min(...cs) / Cc * imgGeo.w, xb = imgGeo.x + (Math.max(...cs) + 1) / Cc * imgGeo.w;
      const ya = imgGeo.y - Math.min(...rs) / R * imgGeo.h, yb = imgGeo.y - (Math.max(...rs) + 1) / R * imgGeo.h;
      const dim = focusSel != null && !it.data.paths.some((q, j) => q.patch === p.patch && focusSel === `${it.key}#${j}`);
      for (const g of [0, .05, .1]) {                    // three nested outlines read as one thick line
        const ln = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([[xa - g, ya + g], [xb + g, ya + g], [xb + g, yb - g], [xa - g, yb - g]].map(([a, b]) => new THREE.Vector3(a, b, 0))),
          new THREE.LineBasicMaterial({color: new THREE.Color(colorOf(p)).multiplyScalar(1.5), transparent: true, opacity: dim ? .2 : 1, depthTest: false}));
        ln.renderOrder = 4; grp.add(ln);
      }
    });
    grp.position.z = imgGeo.z + .08; world.add(grp);
    if (visE > 0) visShift.push({o: grp, x: grp.position.x});        // slides with the picture when a vision block is opened
  }
  function markPickedPatch(r, c) {                     // a patch picked in the vision residual strip: the same patch on the picture, and its path (if drawn)
    let hit = null;
    for (const it of lastItems) if (it.kind === 'patch' && visResid.data?.grid?.join() === it.data.grid?.join()) {
      const k = it.data.paths.findIndex(p => p.patches.some(x => x[0] === r && x[1] === c));
      if (k >= 0) { hit = `${it.key}#${k}`; break; }
    }
    if (!lastItems.some(i => i.kind === 'patch')) return;
    clearVisPatch();
    visPatch = {r0: r, c0: c, r1: r, c1: c, rows: visResid.data?.grid?.[0] || 0, cols: visResid.data?.grid?.[1] || 0};
    const mine = visPatch; visPatchT = setTimeout(() => { if (visPatch === mine) { clearVisPatch(); requestRender(); } }, 7000);
    focusSel = hit; build();
  }
  function buildLens(it, li, n, base) {
    const {data, label: src} = it, col = it.color = OVER_COLORS[li % OVER_COLORS.length];
    if (!data?.last_top) { notes.push(`logit lens ${src} was recorded before per-layer top tokens were saved: open it and press Replay to draw it here`); return; }
    const L = Math.min(data.last_top.length, nL()), useT = !!data.target_prob?.length, tok = t => JSON.stringify(t);
    const val = l => Math.max(0, Math.min(1, useT ? data.target_prob[l] : data.last_top1_p[l]));
    const z = (li - (n - 1) / 2) * .9;                        // equal values of several runs must not hide each other
    const pts = Array.from({length: L}, (_, l) => new THREE.Vector3(sitePoint(l, 'resid_post').x, base + val(l) * LENS_H, z));
    const fk = `${it.key}`, dim = focusSel != null && focusSel !== fk, lit = focusSel === fk, name = short((data.prompt || '').replace(/\s+/g, ' ').trim() || src, 40);
    const t = overTube(pts, col, lit ? .16 : .09, {opacity: dim ? .12 : .95}); t.userData = {focus: fk};
    const hitT = tube(pts, col, .45, {opacity: 0}); hitT.material.depthWrite = false;
    hitT.userData = {focus: fk, aria: `logit lens "${name}" — click to focus this line`}; pick.push(hitT);
    pts.forEach((q, l) => {
      const s = new THREE.Mesh(new THREE.SphereGeometry(lit ? .26 : .18, 10, 8), new THREE.MeshBasicMaterial({color: col, transparent: dim, opacity: dim ? .12 : 1}));
      s.position.copy(q); world.add(s); pick.push(s); overThick.push(s);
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
    const trajs = lastItems.filter(i => i.kind === 'traj'), lenses = lastItems.filter(i => i.kind === 'lens'), patches = lastItems.filter(i => i.kind === 'patch');
    overTop = 0; visTop = 0;
    const floor = Math.max(SLAB.h, bay ? STREAM.y + bay.hi : 0) + BAND_GAP;      // the plates and an opened block (the residual tiles stay round the stream, well below)
    trajY = Math.max(TRAJ_Y, floor + TRAJ_S);
    const banded = trajs.length > 0 || patches.some(i => i.data?.lm_layers?.length);      // something stands in the trajectory band above the layers
    if (banded) overTop = trajY + TRAJ_S;
    trajs.forEach(buildTraj); patches.forEach(buildPatch);
    if (lenses.length) { const base = banded ? trajY + TRAJ_S + 3 : Math.max(7.5, floor); lenses.forEach((it, li) => buildLens(it, li, lenses.length, base)); overTop = base + LENS_H; }
    overTop = Math.max(overTop, visTop);
  }
  // the overlay list: one row per thing drawn above the model
  const overName = ov => {
    const o = ov.kind === 'run' && otherModel(runCache[ov.id]);
    if (o) return `run #${ov.id} · ${o.split(/[\\/]/).pop()}${lastItems.some(i => i.ov === ov) ? '' : ' · not drawn'}`;
    if (ov.kind === 'run') { const d = runCache[ov.id], p = d?.inputs?.prompts ? `${d.inputs.prompts.split('\n').filter(Boolean).length} prompts` : '';
      if (d?.tool === 'patch_trajectory') { const n = new Set((d.result?.data?.paths || []).map(x => x.patch)).size; return `patch trajectories · run #${ov.id} · ${n} patch${n === 1 ? '' : 'es'}`; }
      return d?.tool === 'layer_trajectory_3d' ? `trajectories · run #${ov.id}${p ? ' · ' + p : ''}` : d?.tool === 'logit_lens' ? `logit lens · run #${ov.id} · ${String(d.inputs?.prompt ?? '').replace(/\s+/g, ' ')}` : `run #${ov.id}`; }
    const a = artById(ov.id); return a ? `${a.type === 'trajectory' ? 'saved set' : a.type} #${a.id} · ${a.name}` : `artifact #${ov.id}`;
  };
  function renderOver() {
    const list = st.overlays.filter(o => !(o.kind === 'run' && otherModel(runCache[o.id]) && !lastItems.some(i => i.ov === o))), runs = list.filter(o => o.kind === 'run' && runCache[o.id]?.tool);
    overEl.hidden = !list.length;
    if (!list.length) { overEl.textContent = ''; return; }
    overEl.innerHTML = `<div class="so-h"><b class="hint" title="Results drawn as lines over the 3D model; hide or remove each one here">Above the model</b>${runs.length > 1 ? '<button data-act="saveall" title="Copy all run lines into one saved trajectory set">save all as set</button>' : ''}</div>` +
      (lastItems.some(i => i.kind === 'traj' && i.data?.paths) ? '<div class="so-scale"><span>trajectory scale</span><span class="sc-seg" role="group" aria-label="Trajectory scale">' +
        [['one', 'one for all layers', 'true scale: early layers where the prompts are nearly the same lie together'],
         ['layer', 'each layer', 'each layer blown up to its own spread: shows the arrangement early on, not the size of the gap']]
          .map(([v, text, tip]) => `<button type="button" data-act="scale" data-scale="${v}" aria-pressed="${trajScale === v}" title="${tip}">${text}</button>`).join('') + '</span></div>' : '') +
      list.map(ov => {
        const k = `${ov.kind}:${ov.id}`, it = lastItems.find(i => i.ov === ov), rot = ov.kind === 'art' && artById(ov.id)?.type === 'rotation';
        const chip = rot ? css('--accent') : (it?.color ?? css('--border-strong')), nm = overName(ov), isRun = ov.kind === 'run' && runCache[ov.id]?.tool;
        return `<div class="so-row${ov.hidden ? ' off' : ''}" data-k="${k}"><span class="so-chip" style="--chip:${chip}"></span>
          <button class="so-name" data-act="open" title="${nm.replace(/"/g, '&quot;')} (open in the inspector)">${nm.replace(/</g, '&lt;')}</button>
          ${rot ? `<button data-act="tile" title="Between the models: small spheres (top rotation plane as a 3D rotation) or flat matrix tiles">${(ov.tile || 'sphere') === 'sphere' ? 'spheres' : 'tiles'}</button>` : ''}
          ${rot && (ov.tile || 'sphere') === 'texture' ? `<button data-act="view" title="Tile colours: |R − I| (how far from no change) or |R| (the matrix itself)">${(ov.view || 'rmi') === 'rmi' ? '|R−I|' : '|R|'}</button>` : ''}
          ${isRun ? '<button data-act="save" title="Copy this run\'s lines into a saved trajectory set">save</button>' : ''}
          <button class="icon" data-act="eye" aria-pressed="${!ov.hidden}" aria-label="${ov.hidden ? 'Show' : 'Hide'} in the scene" title="${ov.hidden ? 'Show' : 'Hide'} (data is kept)">${ov.hidden ? '○' : '◉'}</button>
          <button class="icon" data-act="rm" aria-label="Remove from the scene" title="Remove from the scene (never deletes the run or artifact)">×</button></div>` +
          (ov.hidden ? '' : lastItems.filter(i => i.ov === ov).flatMap(i => i.lines || []).map(l => `<button class="so-line${focusSel === l.fk ? ' on' : ''}" data-act="focus" data-fk="${l.fk}" style="--chip:${l.col}" title="${String(l.name).replace(/"/g, '&quot;')} (click to focus this line: its label and top tokens show in the scene)"><span class="so-chip"></span>${short(l.name, 34).replace(/</g, '&lt;')}</button>`).join(''));
      }).join('');
  }
  overEl.addEventListener('click', async e => {
    const b = e.target.closest('button'), row = b?.closest('[data-k]');
    if (b?.dataset.act === 'saveall') { try { await store.saveTrajectorySet(st.overlays.filter(o => o.kind === 'run' && runCache[o.id]?.tool).map(o => o.id)); } catch (err) { toast(err.message, 'error'); } return; }
    if (b?.dataset.act === 'scale') {
      trajScale = b.dataset.scale;
      try { localStorage.setItem(TRAJ_SCALE_KEY, trajScale); } catch { /* storage blocked */ }
      build(); overEl.querySelector(`[data-scale="${trajScale}"]`)?.focus(); return;
    }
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
  store.on('overlays', () => { const before = overTop; focusSel = null; build(); if (overTop !== before) { const t0 = camTouch; setTimeout(() => { if (overTop !== before && camTouch === t0) frameView(); }, 500); } });   // data may still be loading: re-check once, then fit the bands in view
  // a trajectory / logit-lens run that just finished is drawn straight away (a new trajectory run, of text or of patches, replaces the earlier one's lines,
  // lens runs accumulate); runs that already existed at page load are not drawn by themselves
  const seenRun = {};
  store.on('runs', () => {
    const TRAJ = ['layer_trajectory_3d', 'patch_trajectory'];          // one family: at most one of their runs is drawn
    for (const [family, tools] of [['traj', TRAJ], ['lens', ['logit_lens']]]) {
      const done = (st.runs || []).filter(x => tools.includes(x.tool) && x.status === 'done').sort((a, b) => a.id - b.id), top = done.at(-1)?.id ?? 0;
      if (seenRun[family] !== undefined && !hasUnits(st.structure)) for (const r of done.filter(x => x.id > seenRun[family])) {
        if (family === 'traj') st.overlays = st.overlays.filter(o => !(o.kind === 'run' && TRAJ.includes(runCache[o.id]?.tool)));
        store.overlayAdd('run', r.id);
        toast(`${family === 'lens' ? 'Logit-lens line' : r.tool === 'patch_trajectory' ? 'Patch trajectories' : 'Trajectories'} of run #${r.id} ${family === 'lens' ? 'is' : 'are'} drawn above the ${r.tool === 'patch_trajectory' ? 'model' : 'layers'} (list at the top left of the scene)`);
      }
      seenRun[family] = Math.max(seenRun[family] ?? 0, top);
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
    const vis = src.every(s => s.vis), Ly = vis ? 'V' : 'L', rail = vis ? [VIS.y, VIS.z] : [STREAM.y, STREAM.z];     // vision graph: both node columns hang off their vision blocks, not off the language-model stream
    const n = Math.max(g?.src_feats?.length ?? 0, g?.dst_feats?.length ?? 0, 4), zEnd = gz + (n - 1) * 1.25;
    label(new THREE.Vector3((s0.x + s1.x) / 2, 0, zEnd + 2), `graph #${a.id} · ${short(a.name, 24)} · ${Ly}${src[0].layer}→${Ly}${src[1]?.layer}`, {oid, cls: 'ext ext-graph', aria: `circuit graph #${a.id} ${a.name}`});
    if (!g || g === 'loading' || g.error) return zEnd + 5;
    const pos = (x, i) => new THREE.Vector3(x, .6, gz + i * 1.25), lift = Math.min(3.5, 1 + Math.abs(s1.x - s0.x) * .03);   // low arcs: high ones cross the coder blocks behind
    const P = gparts[a.id] = {nodes: {}, edges: {}, pos: {}, g};
    const labOf = k => k[0] === 's' ? (g.src_labels?.[+k.slice(2)] ?? g.src_feats[+k.slice(2)]) : (g.dst_labels?.[+k.slice(2)] ?? g.dst_feats[+k.slice(2)]);
    const node = (key, p, i) => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(.38, 16, 12), mat(C.mixed, {transparent: true}));
      m.position.copy(p); m.userData = {oid, aria: `feature ${labOf(key)} — click to trace its paths`, gnode: {g: a.id, key}};
      world.add(m); pick.push(m); P.nodes[key] = m; P.pos[key] = p;
      if (i === 0) tube([new THREE.Vector3(p.x, rail[0], rail[1]), new THREE.Vector3(p.x, p.y, p.z - .4)], C.edge, .05);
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
    label(pos(s0.x, -1), `${Ly}${src[0].layer} ${g.src_site ?? ''} · ${g.src_clt ? `CLT #${g.src_clt}` : `SAE #${g.src_sae}`} features`, {cls: 'wire', when: lv => lv !== 'model'});
    label(pos(s1.x, -1), `${Ly}${src[1].layer} ${g.dst_site ?? ''} · ${g.dst_clt ? `CLT #${g.dst_clt}` : `SAE #${g.dst_sae}`} features`, {cls: 'wire', when: lv => lv !== 'model'});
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
    if (sel && sel.nodes.size && !lit.E.size) notes.push('no edge between the picked features in this graph');
    return zEnd + 5;
  }

  // ---------- running builds (transcoder / SAE / crosscoder / graph): a dashed placeholder where the result will land
  const jobInputs = {};                    // run id -> inputs | 'loading'
  let jobLabels = {}, jobKey = '';
  const building = () => (st.jobs || []).filter(j => j.status === 'running' && BUILDS[j.tool]);
  function jobLayers(j) {
    const inp = jobInputs[j.run_id]; if (!inp || inp === 'loading') return [];
    if (j.tool === 'train_transcoder') return [+inp.layer, +(inp.out_layer >= 0 ? inp.out_layer : inp.layer), ...String(inp.more_layers || '').split(',').filter(x => x.trim()).map(Number)];
    if (j.tool === 'train_vae') return isVisSite(inp.in_site) ? [] : [+inp.layer, +(inp.out_layer >= 0 ? inp.out_layer : inp.layer)];
    if (j.tool === 'train_clt') return cltLayers({layers: String(inp.layers || '')});
    if (j.tool === 'clt_graph') return [+inp.src_layer, +inp.dst_layer].filter(Number.isFinite);
    if (j.tool === 'train_crosscoder') return String(inp.sources || '').split(/\n/).map(l => parseInt(l)).filter(Number.isFinite);
    if (j.tool === 'feature_graph') return [inp.src_sae, inp.dst_sae].map(id => { const a = artById(+id); return a ? sourcesOf(a).find(x => !x.vis)?.layer : undefined; }).filter(Number.isFinite);
    if (j.tool === 'train_sae') { const m = artById(+inp.acts)?.meta; return m?.layer != null && !isVisSite(m.site) ? [+m.layer] : []; }
    return [];
  }
  function jobVisSites(j) {              // the vision-encoder / projector sites a running build reads: anchored to the vision column, not to a language-model layer
    const inp = jobInputs[j.run_id]; if (!inp || inp === 'loading') return [];
    if (j.tool === 'train_sae') { const m = artById(+inp.acts)?.meta; return m && isVisSite(m.site) ? [{layer: +m.layer || 0, site: m.site, vis: true}] : []; }
    if (j.tool === 'train_vae') return isVisSite(inp.in_site) ? [{layer: +inp.layer || 0, site: inp.in_site, vis: true}] : [];
    if (j.tool === 'feature_graph') return [inp.src_sae, inp.dst_sae].flatMap(id => { const a = artById(+id); return a ? sourcesOf(a).filter(x => x.vis).slice(0, 1) : []; });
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
      const ls = jobLayers(j).filter(L => layout[L]), vss = jobVisSites(j).filter(anchorOk); if (!ls.length && !vss.length) continue;
      const xs = [...ls.map(L => (layout[L].x0 + layout[L].x1) / 2), ...vss.map(x => sitePoint(x.layer, x.site).x)], cx = (Math.min(...xs) + Math.max(...xs)) / 2, key = Math.round(cx / P);
      laneSlots[key] = (laneSlots[key] ?? -1) + 1;
      const z = (ls.length ? LANE_Z : VIS.z + VIS.d / 2 + 7) + laneSlots[key] * SLOT_Z, oid = `run:${j.run_id}`;
      const b = box(cx, 0, z, 3.8, 2.2, 2.4, C.ext, {oid, aria: jobText(j)});
      b.material.setValues({transparent: true, opacity: .3});
      b.userData.edges.material = new THREE.LineDashedMaterial({color: C.accent, dashSize: .35, gapSize: .25}); b.userData.edges.computeLineDistances();
      b.userData.hl = C.accent;
      const tubes = [...ls.map(L => sitePoint(L, 'resid_post')), ...vss.map(x => sitePoint(x.layer, x.site))].map(sp => tube(arc(sp, new THREE.Vector3(cx, 1.1, z - 1.2), 2.2), C.accent, .04, {opacity: .45}));
      // live work: the block fills with the job's real progress, a scan light sweeps it, and pulses run along the arcs from the layers into it
      const glow = () => new THREE.MeshBasicMaterial({color: new THREE.Color(C.accent).multiplyScalar(1.5), transparent: true, opacity: .4, depthWrite: false, blending: THREE.AdditiveBlending});
      const fill = new THREE.Mesh(new THREE.BoxGeometry(3.5, 2, 2.1), glow()), scan = new THREE.Mesh(new THREE.BoxGeometry(3.9, .07, 2.5), glow());
      fill.position.set(cx, 1.1, z); scan.position.set(cx, 1.1, z); fill.renderOrder = scan.renderOrder = 3; scan.material.opacity = .9; world.add(fill, scan);
      const pulses = tubes.flatMap(tb => [0, .5].map(o => { const m = new THREE.Mesh(new THREE.SphereGeometry(.16, 10, 8), new THREE.MeshBasicMaterial({color: new THREE.Color(C.accent).multiplyScalar(2.6)})); m.renderOrder = 3; world.add(m); return {m, o, path: tb.geometry.parameters.path}; }));
      const jid = j.id, still = reduced.matches;
      const tickJob = t => {
        const p = Math.max(.03, Math.min(1, (st.jobs || []).find(x => x.id === jid)?.progress || 0));
        fill.scale.y = p; fill.position.y = .1 + p;                                      // anchored at the bottom, height = progress
        scan.position.y = .1 + (.5 + .5 * Math.sin(t * 2.4)) * 2; b.material.opacity = .26 + .1 * Math.sin(t * 3);
        for (const q of pulses) { const u = (t * .45 + q.o) % 1; q.m.position.copy(q.path.getPoint(u)); q.m.scale.setScalar(.5 + 1.1 * Math.sin(Math.PI * u)); }
      };
      tickJob(0); jobAnims.push(tickJob);
      jobLabels[j.id] = label(new THREE.Vector3(cx, 2.4, z), jobText(j), {oid, cls: 'ext building', aria: jobText(j)});
    }
  }
  store.on('jobs', () => {
    const key = building().map(j => j.id + (jobInputs[j.run_id] ? '+' : '')).join();
    if (key !== jobKey) return build();
    for (const j of building()) { const n = jobLabels[j.id]; if (n) { n.textContent = jobText(j); n.title = jobText(j); } }
    updateCtl(); requestRender();
  });
  store.on('newArtifacts', list => list.forEach(a => {
    const L = sourcesOf(a).filter(x => !x.vis).map(x => x.layer).filter(Number.isFinite), hasVis = sourcesOf(a).some(x => x.vis);
    const units = unitsText(a);                                     // a UNet: not drawn here, the library row says the same
    toast(`${a.type} #${a.id}${a.name ? ` '${a.name}'` : ''} is ready${units ? ` — shown at ${units}` : L.length ? ` — shown at ${[...new Set(L)].map(l => 'L' + l).join(', ')}` : hasVis ? ' — shown on the vision encoder' : ''}`, 'ok');
  }));


  // ---------- the real flow through one component (component view): stream -> (router -> experts | projections -> heads) -> add node, lit in that order
  const expAct = {};
  function expertNorms(L, tok) {                       // |hidden activation| of every expert for one token (moe_expert_act), null until it has arrived
    const key = `${L}|${st.moe.prompt}|${tok}`, c = expAct[key];
    if (c) return c.norms || null;
    expAct[key] = {norms: null};
    api(`/api/model/moe_expert_act?layer=${L}&prompt=${encodeURIComponent(st.moe.prompt)}&token=${tok}`).then(d => {
      const v = unb64(d.b64, d.n_experts * d.n), out = [];
      for (let e = 0; e < d.n_experts; e++) { let t = 0; for (let i = 0; i < d.n; i++) t += v[e * d.n + i] ** 2; out.push(Math.sqrt(t / d.n)); }
      expAct[key].norms = out; build();
    }).catch(() => { expAct[key].norms = null; });
    return null;
  }
  function flowMesh(items, width = .22) {                 // items: {a, b, str, col, stage}; one ribbon each, pulse walks stage by stage
    const o = {pos: [], dir: [], side: [], t: [], L: [], str: [], col: [], idx: []};
    for (const it of items) {
      const mid = it.a.clone().lerp(it.b, .5); mid.y += (it.b.y - it.a.y) * .0; mid.z += it.lift ?? 0;
      ribbon(new THREE.QuadraticBezierCurve3(it.a, mid, it.b), 16, Math.max(.04, Math.min(1, it.str)), it.col, t => it.stage + t, o);
    }
    const g = new THREE.Group(); g.userData.warp = true; ribbonMesh(g, o, width, 1, 4, 1.1, OPENR); detail.push(g); world.add(g);
  }

  // ---------- mixture-of-experts block: the router, every expert spread out above it, and one connection per expert.
  // Which experts the prompt's tokens actually went to is read from the routers during a real forward pass (/api/model/moe_routing).
  let moeKey = '', moeBusy = false;
  function ensureMoe() {
    const mv = st.moe, key = `${st.structure?.model?.source}|${mv.prompt}|${(st.stack || []).map(i => i.id + ':' + i.enabled).join()}|${JSON.stringify(st.loraState)}`;
    if (moeKey === key || moeBusy) return;
    moeBusy = true; moeKey = key;
    api(`/api/model/moe_routing?prompt=${encodeURIComponent(mv.prompt)}`).then(d => { mv.data = d; moeBusy = false; mv.tok = Math.min(mv.tok < 0 ? 1e9 : mv.tok, d.tokens.length - 1); store.emit('moe', mv); })
      .catch(e => { moeBusy = false; mv.data = null; toast(`expert routing: ${e.message}`, 'err'); });
  }
  store.on('moe', () => build());
  // ---------- a block unfolding: the layer splits at the block (everything after it slides right by bay.extra), the abstract plate travels to the
  // middle of the gap and shrinks away while its real parts grow into the bay column by column; strands light stage by stage. Back = the same in reverse.
  const OPEN = {value: 1}, OPENR = {value: 1}, OPEN_MS = 1700, CLOSE_MS = 900;
  let openNodes = [], openKey = '', openT0 = 0, openRaf = 0, closing = null, shiftObjs = [], hideObjs = [], standIn = null;
  const openAt = () => OPEN.value > .9;
  function openApply() {
    const v = OPEN.value, sp = ease(Math.min(1, v / .4)), g = Math.max(0, Math.min(1, (v - .3) / .7)), off = bay ? bay.extra * (1 - sp) : 0;
    SPLIT.value.set(bay?.s ?? 0, bay?.extra ?? 0, off > 1e-3 ? off : 0);
    for (const s of shiftObjs) s.o.position.x = s.x - SPLIT.value.z;
    for (const s of visShift) { const x = s.x + (s.r ? -(visER - visER0) : (visE - visE0)) * (1 - sp); if (s.p) s.p.x = x; else s.o.position.x = x; }      // an opened vision block: what lies before it slides aside
    for (const h of hideObjs) h.o.visible = h.v && SPLIT.value.z === 0;
    if (standIn) {                                                     // the abstract plate: rides the split to the middle of the bay, then gives way to the parts
      const k = Math.min(1, g * 2.2), u = standIn.userData;
      standIn.position.x = u.x0 + (u.x1 - u.x0) * sp; standIn.scale.set(1, 1 - .85 * k, 1 - .85 * k);
      standIn.material.opacity = u.op * (1 - k); u.edges.material.opacity = 1 - k; standIn.visible = k < 1;
    }
    const nc = (bay?.cols ?? visBay?.cols ?? 3) + 1;
    for (const n of openNodes) {
      const t = Math.max(0, Math.min(1, g * nc - n.col)), e = t * t * (3 - 2 * t);
      n.mesh.position.lerpVectors(n.from, n.to, e); n.mesh.position.x = warpX(n.mesh.position.x);
      n.mesh.scale.setScalar(.15 + .85 * e); n.mesh.visible = t > .02;
    }
    OPENR.value = g * ((bay?.stages ?? visBay?.stages ?? 4) + 1.3) / 4.2;              // ribbon k lights when uOpen*4.2 passes its stage (ribbonMesh shader)
  }
  function openLoop(now) {
    OPEN.value = Math.min(1, (now - openT0) / OPEN_MS); openApply(); requestRender();
    openRaf = OPEN.value < 1 ? requestAnimationFrame(openLoop) : 0;
  }
  function startOpen(key) {                // a new block: play the unfold; a rebuild of the same block (data arrived) keeps the running animation
    if (reduced.matches) { cancelAnimationFrame(openRaf); openRaf = 0; closing = null; openKey = key; OPEN.value = 1; openApply(); return; }
    if (key !== openKey) { cancelAnimationFrame(openRaf); closing = null; openKey = key; OPEN.value = 0; openT0 = performance.now(); openRaf = requestAnimationFrame(openLoop); }
    else if (!openRaf) OPEN.value = 1;
    openApply();
  }
  function closeThen(fn) {                 // fold the open block back (parts shrink, last column first; the plate re-forms; the split closes), then fn()
    if ((!bay && visOpenK == null) || reduced.matches || !openNodes.length) return fn();
    if (closing) { closing = fn; return; }
    closing = fn; cancelAnimationFrame(openRaf); visE0 = 0; visER0 = 0;
    const v0 = OPEN.value, t0 = performance.now(), ms = CLOSE_MS * Math.max(.2, v0);
    const step = now => {
      OPEN.value = Math.max(0, v0 * (1 - (now - t0) / ms)); openApply(); requestRender();
      if (OPEN.value > 0) { openRaf = requestAnimationFrame(step); return; }
      openRaf = 0; const go = closing; closing = null; go?.();
    };
    openRaf = requestAnimationFrame(step);
  }
  function collectShift() {                // after a build: what slides with the split (wholly right of the bay) and what waits for its end (straddles it)
    for (const s of shiftObjs) s.o.position.x = s.x;
    for (const h of hideObjs) h.o.visible = h.v;
    shiftObjs = []; hideObjs = [];
    if (!bay?.extra) return;
    const s = bay.s, e = bay.extra, own = new Set([...openNodes.map(n => n.mesh), standIn]), bb = new THREE.Box3();
    for (const o of world.children) {
      if (o.userData.warp || own.has(o)) continue;                   // shader-warped (stream, sparks, ribbons) or animated by openApply
      bb.setFromObject(o); if (bb.isEmpty()) continue;
      if (bb.min.x >= s + e - 1e-3) shiftObjs.push({o, x: o.position.x});
      else if (bb.max.x > s + 1e-3) hideObjs.push({o, v: o.visible});
    }
  }
  function openBox(f, m, x, y, z, w, h, d, color, o, col) {       // a part: grows out of the middle of the bay into place
    const b = box(x, y - h / 2, z, w, h, d, color, o), to = b.position.clone(), from = new THREE.Vector3((m.x0 + m.x1) / 2, STREAM.y, 0);
    openNodes.push({mesh: b, from, to, col}); return b;
  }
  function fadeOthers(f) {                 // everything that is not part of the opened block recedes: its own layer a little, other layers a lot
    const keep = `mod:${f.layer}:${f.mod}`;
    for (const o of pick) {
      if (!o.material || o.userData.oid === keep) continue;
      const L = /^(?:mod|resid):(\d+)/.exec(o.userData.oid || '')?.[1], own = L != null && +L === f.layer;
      o.material.transparent = true; o.material.depthWrite = false; o.material.opacity = Math.min(o.material.opacity ?? 1, own ? .4 : .12);
      const e = o.userData.edges?.material; if (e) { e.transparent = true; e.opacity = own ? .45 : .15; }
    }
    for (const r of ringMeshes) if (r.userData.ringL !== f.layer) r.material.setValues({transparent: true, opacity: .15});
  }

  // ---------- component level: the focused module's real parts take the place of its plate, in the bay planned by planBay()
  function buildChildren() {
    const f = st.view.focus; if (st.view.level !== 'component' || !f) return null;
    const m = layout[f.layer]?.mods[f.mod]; if (!m) return null;
    fadeOthers(f);
    const SY = STREAM.y, V = (x, y, z) => new THREE.Vector3(x, y, z);
    if (!bay) return {box: new THREE.Box3(V(m.x0 - 3, SY - m.dim.h - 1.5, -m.dim.d * 1.2), V(m.x1 + 3, SY + m.dim.h + 1.5, m.dim.d * 1.2))};   // nothing to unfold: frame the block
    const s = bay.s, ringP = V(m.ring ?? s + bay.W + .6, SY, 0), at = {tap: V(s + BAY.tap, SY, 0), ring: ringP};
    for (const n of bay.nodes) at[n.key] = V(s + n.u, SY + n.y, n.z);
    const tint = new THREE.Color(C[m.kind] || C.norm);
    const grp = m.kind === 'group';
    standIn = box(s + m.w0 / 2, SY - m.dim.h, 0, grp ? m.w0 : .5, m.dim.h * 2, m.dim.d * (grp ? 1 : 2.2), tint.clone().multiplyScalar(grp ? 1 : .4), {glass: true, tint: tint.clone().multiplyScalar(grp ? 2.2 : 1.3)});
    Object.assign(standIn.userData, {x0: s + m.w0 / 2, x1: s + bay.W / 2, op: standIn.material.opacity});
    standIn.userData.edges.material.transparent = true;
    const lab = (n, text, o = {}) => {                               // a part's name: above it, under it (parts below the stream), or radially out of a ring
      const p = n.ly != null ? V(s + n.u, SY + n.ly, n.lz) : V(s + n.u, SY + n.y + (n.under ? -(n.h / 2 + .3 + (n.lo || 0)) : n.h / 2 + .3 + (n.lo || 0)), n.z);
      return label(p, text, {cls: n.under ? 'child' : 'mod child', when: openAt, under: n.under, prio: n.role === 'head' || n.role === 'expert' ? 2 : 1, ...o});
    };
    const low = dit() ? Math.max(bay.lo, m.dim.h + 1) : bay.lo;      // an image transformer: under the neighbour plates too, on two short lines
    const title = (text, o = {}) => label(V(s + bay.W / 2, isFile() ? SY + bay.hi - .5 : SY - low - .3, 0), dit() ? text.replace(/ · click/, '\nclick') : text, {cls: dit() ? 'wire dt-title' : 'wire', when: openAt, under: !isFile(), prio: 0, ...o});
    const res = bay.moe ? buildMoE(f, m, at, lab, title) : buildParts(f, m, at, lab, title);
    flowMesh(res.flow, res.width);
    return {box: new THREE.Box3(V(s - .4, SY - low - (dit() ? 2.6 : 1.4), -bay.halfD), V(ringP.x + 1.2, SY + bay.hi + .3, bay.halfD))};
  }
  function buildParts(f, m, at, lab, title) {                       // attention / dense MLP / any module with children
    const flow = [], tint = new THREE.Color(C[m.kind] || C.attn).multiplyScalar(1.6), mine = (edits[f.layer]?.heads || []).map(String);
    const hd = bay.heads, hn = hd && traceFresh() ? headNorms(f.layer, hd.n) : null;
    const qp = bay.nodes.find(n => n.role === 'proj' && /q_proj$|to_q$|qkv|c_attn$|query/.test(n.key))?.key ?? bay.nodes.find(n => n.role === 'proj')?.key ?? `${f.mod}.q_proj`;
    for (const n of bay.nodes) {
      const p = at[n.key];
      if (n.role === 'head') {                                         // a head: click it and its q_proj rows open in the inspector
        const oid = `mod:${f.layer}:${qp}`, aria = `L${f.layer} attention head ${n.head}`;
        const b = openBox(f, m, p.x, p.y, p.z, n.w, n.h, n.d, C.attn, {oid, aria}, n.col);
        b.userData.head = n.head;
        if (mine.some(x => x.includes(`H${n.head}`) || x === String(n.head))) { b.userData.hl = new THREE.Color(C.modified); b.userData.edges.material.color.set(C.modified); b.material.emissive.set(C.modified).multiplyScalar(.28); }
        if (n.labelled) lab(n, `H${n.head}`, {oid, aria}).dataset.head = n.head;
        continue;
      }
      const c = n.c, oid = `mod:${f.layer}:${c.name}`, file = isFile(), aria = file ? `${Object.keys(c.params || {}).map(k => `${c.tensors?.[k] ?? c.name} ${shape(c.params[k])} ${c.fmt?.[k] ?? ''}`).join('\n')}` : `L${f.layer} ${c.name} ${c.type} ${shape(c.params?.[weightKey(c)])}`;
      const b = openBox(f, m, p.x, p.y, p.z, n.w, n.h, n.d, file || c.kind === 'proj' || n.role === 'out' ? (C[m.kind] || C.attn) : C.norm, {oid, aria}, n.col);
      markBox(b, pickCls(edits[f.layer]?.hl[c.name]));
      lab(n, dit() ? c.name.split('.').pop() : noRun() ? inGroup(c.name, f.mod) : leaf(c), {oid, aria});      // 'to_out.0', not '0'
    }
    for (const e of bay.edges) {
      const a = at[e.a], b = at[e.b]; if (!a || !b) continue;
      flow.push({a, b, str: e.head != null && hn ? .1 + .9 * hn[e.head] : e.str, col: tint, stage: e.stage});
    }
    const nParts = bay.nodes.filter(n => n.c).length;
    if (isFile()) {
      title(`${Ln(f.layer)} · ${groupName(f.mod)} · ${nParts} tensor${nParts === 1 ? '' : 's'} · click one for its weights`, {oid: `mod:${f.layer}:${f.mod}`, aria: `${Ln(f.layer)} ${groupName(f.mod)} (the whole group)`});
      legendShow.push('a group opened: one box per tensor of the file · hover for its full name, shape and format');
      return {flow, width: .1};
    }
    if (m.kind === 'group') {
      title(`L${f.layer} · per-layer input opened · ${nParts} parts · click a part for its weights · click here or press Esc to fold back`, {oid: `mod:${f.layer}:${f.mod}`, aria: `L${f.layer} per-layer input: fold back`}).dataset.close = '1';
      legendShow.push(`the per-layer input branch opened: stream → ${m.m.children.map(c => c.name).join(' → ')} → back into the stream at the ring`);
      return {flow, width: .16};
    }
    title(hd ? `L${f.layer} · ${f.mod} opened · ${hd.n} heads · click a part or a head for its weights` : `L${f.layer} · ${f.mod} opened · ${nParts} parts · click one for its weights`,
      {oid: `mod:${f.layer}:${f.mod}`, aria: `L${f.layer} ${f.mod} (the whole block)`});
    legendShow.push(hd ? `the attention block opened: stream → q / k / v projections (→ q_norm / k_norm) → the ${hd.n} heads ${hn ? '(width of a head strand = the norm of its output) ' : ''}→ o_proj → back into the stream at the ring`
      : 'the block opened: stream → its projections (→ activation) → output projection → back into the stream at the ring');
    return {flow, width: .16};
  }
  function buildMoE(f, m, at, lab, title) {                         // mixture of experts: stream → router → every expert → ring
    const mi = m.m.moe, E = mi.num_experts;
    ensureMoe();
    const R = st.moe.data?.layers?.[f.layer], t = R ? Math.max(0, Math.min(st.moe.tok < 0 ? R.idx.length - 1 : st.moe.tok, R.idx.length - 1)) : -1;
    const chosen = new Map(R ? R.idx[t].map((e, i) => [e, R.w[t][i]]) : []);
    const rid = `mod:${f.layer}:${m.m.name}.${mi.router}`, eid = `mod:${f.layer}:${m.m.name}.${mi.experts}`, flow = [];
    const EA = t >= 0 ? expertNorms(f.layer, t) : null, eMax = EA ? Math.max(...EA, 1e-9) : 1;
    for (const n of bay.nodes) {
      const p = at[n.key];
      if (n.role === 'router') {
        const rb = openBox(f, m, p.x, p.y, p.z, n.w, n.h, n.d, C.attn, {oid: rid, aria: `L${f.layer} router: scores every expert for each token, keeps the top ${mi.top_k ?? '?'}`}, n.col);
        rb.userData.router = true; markBox(rb, edits[f.layer]?.router);
        lab(n, `router · top ${mi.top_k ?? '?'} of ${E}`, {oid: rid});
      } else if (n.role === 'shared') {
        const sid = `mod:${f.layer}:${m.m.name}.${mi.shared}`;
        openBox(f, m, p.x, p.y, p.z, n.w, n.h, n.d, C.norm, {oid: sid, aria: `L${f.layer} shared expert (always on)`}, n.col);
        lab(n, 'shared expert', {oid: sid, aria: 'shared expert (always on)'});
      } else {
        const e = n.expert, w = chosen.get(e), on = w != null, hit = edits[f.layer]?.experts.get(e);
        const eb = openBox(f, m, p.x, p.y, p.z, n.w, n.h, n.d, on ? C.accent : C.norm, {oid: eid, aria: `L${f.layer} expert ${e}${on ? `, weight ${w.toFixed(3)} for this token` : ''}`}, n.col);
        eb.userData.expert = e; eb.userData.chosen = on;
        if (!on) eb.material.setValues({transparent: true, opacity: hit ? .8 : R ? .35 : .8});
        markBox(eb, hit);
        if (n.labelled || on) lab(n, on ? `E${e} · ${w.toFixed(2)}` : `E${e}`, {oid: eid, aria: `expert ${e}`}).dataset.expert = e;
      }
    }
    const rt = new THREE.Color(C.attn).multiplyScalar(1.6), sh = new THREE.Color(C.norm).multiplyScalar(1.6);
    for (const e of bay.edges) {
      const a = at[e.a], b = at[e.b]; if (!a || !b) continue;
      if (e.expert == null) { flow.push({a, b, str: e.str, col: e.b === 'router' ? rt : sh, stage: e.stage}); continue; }
      const x = e.expert, w = chosen.get(x), on = w != null, pr = R ? R.probs[t][x] : 1 / E, mag = EA ? EA[x] / eMax : 1;
      flow.push({a, b, col: new THREE.Color(EXPERT_COLORS[x % 8]).multiplyScalar(1.6), stage: e.stage,
        str: e.route ? Math.min(1, pr * 2.2) : on ? .2 + .8 * mag * Math.min(1, w * (mi.top_k || 1)) : .05});
    }
    title(`L${f.layer} · ${E} experts${R ? ` · token ${t} ${JSON.stringify(st.moe.data.tokens[t])} → experts ${[...chosen.keys()].join(', ')}` : ''} · click an expert for its weights`,
      {oid: `mod:${f.layer}:${m.m.name}`, aria: `L${f.layer} ${m.m.name} (the whole block)`});
    legendShow.push((R ? 'the MoE block opened: stream → router → every expert (width = router probability) → back into the stream at the ring (width = gate weight × the expert\'s activation size for this token; dim = not picked)' : 'experts: reading the router for the prompt…') + ' · click an expert to see its weights');
    return {flow, width: .2};
  }

  // ---------- build the world (on data changes) and frame the camera (on view changes)
  let extra = null, residNote = null;  // what dit.js added around the blocks: {top, boxes}; where its residual line is written
  let legendShow = [], notes = [], childFrame = null, ghostZ = 0, frontZ = 0, laneSlots = {};
  function dispose(o) { o.traverse(c => { c.geos?.forEach(g => g.dispose()); c.geometry?.dispose(); [].concat(c.material || []).forEach(m => { if (m.map && m.map !== _cell) m.map.dispose(); const ut = m.uniforms?.uTex?.value; if (ut) ut.dispose(); m.dispose(); }); }); }
  function build() {
    scene.remove(world); dispose(world); world = new THREE.Group(); scene.add(world);
    tip.hidden = true; hovered = null;
    labelsEl.textContent = ''; labels = []; brackets = []; hotL = null; jobAnims = []; overThick = []; pick = []; slabs = []; detail = []; modelOnly = []; openNodes = []; ringMeshes = []; standIn = null; shiftObjs = []; hideObjs = []; troughOff = false; trough = null; fibres = null; streamFlow = null; expertDots = null; routeInfo = []; playFrame = null; legendShow = []; notes = []; ghostZ = 0; frontZ = 0; overTop = 0; laneSlots = {};
    if (!st.structure || !nL()) {
      if (isFile()) { showLegend(); updateCtl(); syncPlay(); labelsEl.innerHTML = `<div class="sc-empty"><b>No repeated blocks in this file</b><span>Click the model name in the top bar to see its tensors.</span></div>`; requestRender(); return; }
      labelsEl.innerHTML = `<div class="sc-empty"><b>${st.model?.loaded === false ? 'No model loaded' : 'Loading the model structure…'}</b><span>${st.model?.loaded === false ? '<button type="button" data-load>Load a model</button>' : ''}</span></div>`;
      requestRender(); return;
    }
    makeLayout(); if (isFile()) { edits = {}; visEdits = {}; } else { collectEdits(); settleEdits(); }
    buildArch(0, false);
    buildVision();
    buildFlow();
    paintEdits();
    residNote = null;
    extra = store.sceneExtra && dit() ? store.sceneExtra.build({world, label, pick, modelOnly, detail, layout, SLAB, STREAM, requestRender, legend: legendShow, xEnd: xEnd(),
      box, frame: frameBox, pose: () => ({t: controls.target.clone(), p: camera.position.clone()}), fly: q => flyTo(q.t, q.p.distanceTo(q.t), q.p.clone().sub(q.t)), rect: id => meshesOf(id).length ? store.anchorOf(id) : null}) : null;
    if (!isFile()) {                                                 // Stack edits, coders, jobs and overlays belong to models that run
      legendShow.push(...buildExternals(externals()));
      buildJobs();
      buildOverlays();
    }
    if (extra) overTop = Math.max(overTop, extra.top);
    childFrame = buildChildren();
    renderOver();
    markSelection(); updateCtl(); applySee(); applyResid(); applyLevel();
    if (bay && childFrame) { collectShift(); startOpen(`${bay.L}:${bay.mod}`); }        // after applyLevel: hideObjs must record the final visibility
    else if (visOpenK != null && openNodes.length) startOpen(`vis:${visOpenK}:${visSub ?? ''}`);         // an opened vision block unfolds with the same animation
    else { cancelAnimationFrame(openRaf); openRaf = 0; closing = null; openKey = ''; OPEN.value = 1; OPENR.value = 1; SPLIT.value.set(0, 0, 0); }
    requestRender();
  }
  function frameBox(b, dir) {              // fit a world box (or a list of boxes) into the free part of the stage: left of the inspector card, between the toolbar and the caption bar
    const sr = stage.getBoundingClientRect(), w = sr.width || 800, h = sr.height || 600, aspect = w / h, t = Math.tan(FOV * Math.PI / 360);
    const d = (dir ? dir.clone() : camera.position.clone().sub(controls.target)).normalize();
    const r = new THREE.Vector3(0, 1, 0).cross(d); if (r.lengthSq() < 1e-6) r.set(1, 0, 0); r.normalize();
    const u = d.clone().cross(r).normalize();
    const cards = [...document.querySelectorAll('.insp')].map(n => n.getBoundingClientRect())
      .filter(q => q.width > 0 && q.height > 80 && q.right > sr.left + w * .5 && q.left < sr.right && q.top < sr.bottom && q.bottom > sr.top);
    let bot = Math.min(h * .15, 46); const right = cards.length ? Math.max(w * .5, Math.min(...cards.map(q => q.left)) - sr.left - 12) : w, top = Math.min(h * .2, 52), side = dit() && st.view.level === 'component' && w > 700 ? el.querySelector('.dt-card.float') : null;      // an opened block keeps beside the card, not above it
    const left = side && !side.hidden ? Math.max(0, Math.min(w * .35, side.getBoundingClientRect().right - sr.left + 8)) : 0;
    const docked = [visPan?.root, playEl, side ? null : el.querySelector('.dt-card.float')].filter(n => n && !n.hidden).map(n => n.getBoundingClientRect()).filter(q => q.height);
    if (docked.length) bot = Math.min(h * .42, Math.max(bot, sr.bottom - Math.min(...docked.map(q => q.top)) + 24));        // the vision residual maps / the layer card cover the bottom: stay above them (24 = the picture's name)
    const cx = (left + right) / w - 1, cy = (bot - top) / h, hx = (right - left) / w * .9, hy = (1 - (top + bot) / h) * .88;     // the free region in NDC: centre and half size
    const boxes = [].concat(b), pts = boxes.flatMap(bx => [bx.min.x, bx.max.x].flatMap(X => [bx.min.y, bx.max.y].flatMap(Y => [bx.min.z, bx.max.z].map(Z => new THREE.Vector3(X, Y, Z)))));
    const c = boxes.reduce((a, bx) => a.union(bx), new THREE.Box3()).getCenter(new THREE.Vector3()), q = new THREE.Vector3(); let dist = 6;
    for (const p of pts) { q.copy(p).sub(c); const z = q.dot(d); dist = Math.max(dist, z + Math.abs(q.dot(r)) / (t * aspect * hx), z + Math.abs(q.dot(u)) / (t * hy)); }
    const target = c.clone().addScaledVector(r, -cx * dist * t * aspect).addScaledVector(u, -cy * dist * t);
    // measure what is really projected and correct until it fills the free region, so perspective wastes no room and cuts nothing
    for (let pass = 0; pass < 12; pass++) {
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      for (const p of pts) { q.copy(p).sub(target); const k = Math.max(1, dist - q.dot(d)), x = q.dot(r) / (k * t * aspect), y = q.dot(u) / (k * t); x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
      target.addScaledVector(r, ((x0 + x1) / 2 - cx) * dist * t * aspect).addScaledVector(u, ((y0 + y1) / 2 - cy) * dist * t);
      dist = Math.max(6, dist * Math.max((x1 - x0) / 2 / hx, (y1 - y0) / 2 / hy));
    }
    flyTo(target, dist, d);
  }
  // what the model view has to show: the language model, and (VLM) the vision column behind it with the picture standing at its left end
  function modelBoxes() {
    const B = (x0, y0, z0, x1, y1, z1) => new THREE.Box3(new THREE.Vector3(x0, y0, z0), new THREE.Vector3(x1, y1, z1));
    const lm = B(-7, -1, -SLAB.d / 2, xEnd() + 7, Math.max(SLAB.h, overTop) + 1, SLAB.d / 2);       // overTop: the bands above the model
    if (!visBlocks()) return [lm, ...(extra?.boxes || [])];
    const x0 = VIS.endX - (visBlocks() - 1) * VIS.pitch - 1;
    return [lm, B(x0, -1, VIS.z - VIS.d / 2, VIS.projX + 2, Math.max(VIS.y + VIS.h / 2 + 4, visTop + 1), VIS.z + VIS.d / 2 + 2), imgBox ?? B(visX0() + 7 - IMG, 0, VIS.z, visX0() + 7, IMG, VIS.z)];
  }
  // default view direction: the three-quarter view; a long model is seen from further round and lower, so it recedes in perspective instead of lying as a thin far diagonal
  const DIR_LONG = new THREE.Vector3(-0.71, 0.35, 0.61).normalize();
  function homeDir() { const n = xEnd() + 15 + (visBlocks() ? visBlocks() * VIS.pitch + IMG + 8 : 0), t = Math.max(0, Math.min(1, (n - 200) / 200)); return DIR0.clone().lerp(DIR_LONG, t).normalize(); }
  let homePose = null;                     // where the last whole-model framing put the camera: still there = the user has not moved, so a resized stage is re-framed
  function frameView(dir = null) {
    if (!nL()) return;
    framedAt = performance.now();
    if (st.view.level === 'model') { frameBox(modelBoxes(), dir); homePose = tween?.b.p.clone() ?? null; return; }
    if (st.view.level === 'component' && childFrame?.box) return frameBox(childFrame.box, dir);
    const v = st.view, w = el.clientWidth || 800, h = el.clientHeight || 600, aspect = w / h, t = Math.tan(FOV * Math.PI / 360);
    const s = spanOf(), front = Number.isFinite(frontZ) ? Math.max(0, frontZ - 14) : 0, target = new THREE.Vector3((clampFirst(v.first) + s / 2) * P, STREAM.y + 1.2, 3 + ghostZ / 2 + front / 2), width = s * P + 8;
    let height = 18 + Math.abs(ghostZ) + front * .6;
    if (overTop) { target.y += 5 + (overTop - 12) / 2; height += 9 + (overTop - 12); }
    flyTo(target, Math.max(width / 2 / t / aspect, height / 2 / t) * 1.25, dir);
  }

  // ---------- labels: project each frame
  function placeLabels() {
    const w = stage.clientWidth, h = stage.clientHeight, lvl = st.view.level, v = new THREE.Vector3(), warp = SPLIT.value.z > 0, queue = [], fixed = [], taken = [];
    measurePitch(w, h);
    const barEnd = dit() ? ctl.getBoundingClientRect().bottom - stage.getBoundingClientRect().top : 0;     // no label under the toolbar
    store.sceneExtra?.frame(camera, w, h);
    for (const l of labels) {
      if (l.near) l.under = lvl === 'layer';
      v.copy(l.near && l.under ? l.near : l.p); if (warp) v.x = warpX(v.x); v.project(camera);
      const badge = l.node.classList.contains('badge');           // an edit's tag is never cut off at the top: it stops below the toolbar
      const vis = v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < (badge ? 1.6 : 1.05) && l.when(lvl) && (badge || !(barEnd && (1 - v.y) / 2 * h < barEnd + 22));
      if (!vis) { l.node.hidden = true; continue; }
      const sx = (v.x + 1) / 2 * w; let sy = (1 - v.y) / 2 * h + l.dy;
      if (badge) sy = Math.max(sy, ctlEl.offsetTop + ctlEl.offsetHeight - stage.offsetTop + 30 - l.dy);
      if (l.prio == null) { l.node.hidden = false; let cx = sx; if (l.clamp || badge) { if (!l.bw) l.bw = l.node.offsetWidth; cx = Math.max(l.bw / 2 + 4, Math.min(w - l.bw / 2 - 4, sx)); } l.node.style.transform = `translate(${cx.toFixed(1)}px, ${sy.toFixed(1)}px) translate(-50%, ${l.under ? '0' : '-100%'})`; }
      else queue.push({l, sx, sy, z: v.z});
      if (l.prio == null) fixed.push({l, sx, sy});
    }
    if (!queue.length) return;
    queue.sort((a, b) => a.l.prio - b.l.prio || a.z - b.z);        // greedy dodge: title first, then parts, then heads / experts; nearer before farther
    for (const {l, sx, sy} of fixed) {                              // the labels that never move (L0, V3 ...) are taken ground
      if (!l.bw || !l.bh) { l.bw = l.node.offsetWidth; l.bh = l.node.offsetHeight; }
      const y0 = l.under ? sy : sy - l.bh; taken.push([sx - l.bw / 2, y0, sx + l.bw / 2, y0 + l.bh]);
    }
    if (dit()) {                                                    // an image transformer: the toolbar and the floating card are taken ground too
      const sr = stage.getBoundingClientRect();
      for (const e of [ctl, document.querySelector('.dt-card.float:not([hidden])')]) {
        const r = e?.getBoundingClientRect(); if (r?.width) taken.push([r.left - sr.left, r.top - sr.top, r.right - sr.left, r.bottom - sr.top]);
      }
    }
    const free = (x0, y0, x1, y1) => !taken.some(r => x0 < r[2] && x1 > r[0] && y0 < r[3] && y1 > r[1]);
    const topOf = ([a, b], x0, x1) => {                             // highest screen point of a world segment between two screen x
      const [p, q] = [a, b].map(e => { v.copy(e); if (warp) v.x = warpX(v.x); v.project(camera); return {x: (v.x + 1) / 2 * w, y: (1 - v.y) / 2 * h, ok: v.z < 1}; });
      if (!p.ok || !q.ok) return Infinity;
      const lo = Math.max(x0, Math.min(p.x, q.x)), hi = Math.min(x1, Math.max(p.x, q.x)); if (lo > hi || Math.abs(q.x - p.x) < 1) return lo > hi ? Infinity : Math.min(p.y, q.y);
      const at = x => p.y + (q.y - p.y) * (x - p.x) / (q.x - p.x); return Math.min(at(lo), at(hi));
    };
    for (let {l, sx, sy} of queue) {
      l.node.hidden = false;
      if (!l.bw) { l.bw = l.node.offsetWidth; l.bh = l.node.offsetHeight; }   // measured once (the text never changes)
      const bw = l.bw + 4, bh = l.bh + 2; let x0 = l.end ? sx - bw : sx - bw / 2, top = null;
      if (l.clamp) x0 = Math.max(2, Math.min(w - bw - 2, x0));
      if (l.over) sy = Math.max(bh + 2, Math.min(sy, ...l.over.map(e => topOf(e, x0, x0 + bw) - 5)));
      for (const k of l.ks ?? [0, 1, -1, 2, -2]) {                  // k > 0: further away from the part
        const y0 = (l.under ? sy : sy - bh) + k * bh * (l.under ? 1 : -1);
        if (l.prio === 0 || free(x0, y0, x0 + bw, y0 + bh)) { top = y0; break; }
      }
      if (top == null) { l.node.hidden = true; continue; }
      taken.push([x0, top, x0 + bw, top + bh]);
      l.node.style.transform = `translate(${(x0 + 2).toFixed(1)}px, ${top.toFixed(1)}px)`;
    }
  }

  // ---------- selection, hover, picking
  let brackets = [], hotL = null;
  function hotLayer(L) {                 // pointing at a layer's label or at any of its plates lights the whole layer and its label
    const tint = (l, on) => {
      for (const m of pick) { const o = m.userData.oid; if (m.userData.edges && o !== st.selection && (o === `resid:${l}` || o?.startsWith(`mod:${l}:`))) m.userData.edges.material.color.set(on ? C.accent : m.userData.hl ?? C.edge); }
      brackets[l]?.material.color.set(on ? C.accent : C.mixed);
      labelsEl.querySelector(`.lay[data-oid="resid:${l}"]`)?.classList.toggle('hot', on);
    };
    if (hotL != null) tint(hotL, false);
    hotL = L; if (L != null) tint(L, true);
    requestRender();
  }
  const layerOfOid = id => { const p = parseId(id); return p?.kind === 'resid' || p?.kind === 'mod' ? p.layer : null; };
  labelsEl.addEventListener('pointerover', e => hotLayer(layerOfOid(e.target.closest('[data-oid]')?.dataset.oid)));
  labelsEl.addEventListener('pointerout', () => hotLayer(null));
  const meshesOf = oid => pick.filter(m => m.userData.oid === oid && m.userData.edges);
  function markSelection() {
    for (const m of pick) if (m.userData.edges) m.userData.edges.material.color.set(m.userData.hl ?? C.edge);
    const sm = parseId(st.selection), lit = sm?.kind === 'mod' && !meshesOf(st.selection).length ? `mod:${sm.layer}:${itemName(sm.layer, sm.path)}` : st.selection;
    for (const m of meshesOf(lit)) { m.userData.edges.material.color.set(C.accent).multiplyScalar(2); if (m.material.emissive) m.material.emissiveIntensity = Math.max(m.material.emissiveIntensity, 2.5); }
    labelsEl.querySelectorAll('[data-oid]').forEach(n => n.classList.toggle('sel', n.dataset.oid === st.selection));
    if (st.selection !== visPanSeen) { visPanSeen = st.selection; const vp = parseId(st.selection); if (vp?.kind === 'vis') visPanelFocus(vp.vl); else if (vp?.kind === 'vproj') visPanelFocus(visBlocks()); }          // a vision block selected: its map in the docked panel scrolls into view
    const sp = parseId(st.selection); if (sp?.layer != null && !playing && sp.layer !== Math.round(playL)) { preS = null; playL = sp.layer; playTouched = true; showPlay(false); }   // the playhead follows what you select
    requestRender();
  }
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  function hit(e) {
    const r = canvas.getBoundingClientRect();
    ndc.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
    ray.setFromCamera(ndc, camera);
    return ray.intersectObjects(pick.filter(o => o.visible), false)[0]?.object ?? null;
  }
  // the 3D point under the pointer: the first pickable object, else the horizontal plane through the orbit centre
  function hitPoint(e) {
    hit(e);
    const p = ray.intersectObjects(pick.filter(o => o.visible), false)[0]?.point;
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
    if (visOpenK != null && performance.now() - visOpenAt < 450) return;       // the second press of a double-click: the row has just slid apart, so another block is under the pointer now
    if (st.view.level === 'component' && performance.now() - compOpenAt < 450) return;
    if (performance.now() - enteredAt < 450) return;                                          // the same, after model view -> layer view
    const o = hit(e), u = o?.userData;
    if (u?.imgPlane || u?.heat) {
      const far = imgBox && camera.position.distanceTo(imgBox.getCenter(new THREE.Vector3())) > 45;       // the picture clicked from afar: fly to its close-up (close by, a click on the heatmap copies the token)
      if (far) flyToImage();
      const hh = u.heat ? heatAt(o) : null;
      if (hh && !far) { const t = hh.token != null ? String(hh.token) : `${hh.r},${hh.c}`; navigator.clipboard?.writeText(t).catch(() => {}); toast(`<img ${hh.r},${hh.c}> = ${hh.token != null ? 'token position ' + hh.token : 'patch ' + t} (copied)`, 'ok'); }
      return;
    }
    if (u?.partClick) return u.partClick(ray.intersectObject(o, false)[0]?.point);     // the text encoder / VAE (parts.js)
    if (u?.click) { const uv = ray.intersectObject(o, false)[0]?.uv; if (uv) u.click(uv); return; }
    if (u?.focus != null) { focusSel = focusSel === u.focus ? null : u.focus; return build(); }   // focus one trajectory / lens line
    if (u?.gnode || u?.gedge) return graphClick(u);          // graph: trace paths instead of opening the inspector
    if (!o && (gsel || focusSel != null)) { gsel = null; focusSel = null; return build(); }          // empty space clears a graph highlight
    if (u?.rot) store.set('rotSel', u.rot);
    if (u?.oid && st.view.level === 'model' && slabs.includes(o)) return enterLayer(parseId(u.oid).layer);
    if (u?.oid) { holdTrace(layerOfOid(u.oid)); pickedInScene = true; st.headHint = u.head != null ? {layer: +u.oid.split(':')[1], head: u.head} : null; st.expertHint = u.expert ?? null; store.select(u.oid); pickedInScene = false;
      const pp = parseId(u.oid);                                      // click a plate in model view: open that layer; click a component in layer view: open its flow
      if (pp?.kind === 'mod' && st.view.level === 'layer' && (noRun() ? !pp.path.includes('.') && (isFile() || /attn|mlp/.test(pp.path)) : /self_attn|mlp|^per_layer_input$/.test(pp.path))) { compOpenAt = performance.now(); setLevel('component'); }
      else if (pp?.kind === 'vis') { visClick(pp); visPanelFocus(pp.vl); }                      // a vision block opens like a language-model layer: abstract parts first, then attention / MLP into theirs (again: folds back)
    }   // clicked in 3D: it is already in view, keep the camera
  });
  let enteredAt = -1e9;                  // model view -> the detailed blocks; the second click of a double-click must not then pick whatever flew under the pointer
  function enterLayer(L) { holdTrace(L); enteredAt = performance.now(); setView({level: 'layer', first: Math.max(0, L - 1)}); }
  const justEntered = e => e.detail > 1 && performance.now() - enteredAt < 700;
  canvas.addEventListener('pointermove', e => {
    if (e.buttons) { tip.hidden = true; return; }
    const o = hit(e);
    canvas.style.cursor = o ? 'pointer' : '';
    if (o !== hovered) {         // .set (not .copy): a highlight can be a css string, and .copy on one gave NaN, a black bloom square
      if (hovered?.userData.edges && hovered.userData.oid !== st.selection) hovered.userData.edges.material.color.set(hovered.userData.hl ?? C.edge);
      if (o?.userData.edges && o.userData.oid !== st.selection) { const c = o.userData.edges.material.color; c.set(o.userData.hl ?? C.mixed).multiplyScalar(1.5); }
      hovered = o; hotLayer(layerOfOid(o?.userData.oid));
    }
    const hh = heatAt(o);
    const text = u_tip(o) ?? (hh ? `<img ${hh.r},${hh.c}> ${Number.isFinite(hh.v) ? (Math.abs(hh.v) >= 100 ? hh.v.toFixed(1) : hh.v.toPrecision(3)) : 'n/a'}${hh.token != null ? ` · token ${hh.token}` : ''}` : o?.userData.aria && [o.userData.aria, ...(slabs.indexOf(o) >= 0 ? residInfo(slabs.indexOf(o)) : [])].join('\n'));   // a layer plate adds what the trace says about it
    heatHover(hh ? text : null);                       // off the picture: the legend's readout goes back to its hint
    tip.hidden = !text; clearTimeout(tipT);
    if (text) { const r = stage.getBoundingClientRect(); tip.style.whiteSpace = 'pre-line'; tip.textContent = text; tip.style.transform = `translate(${e.clientX - r.left + 14}px, ${e.clientY - r.top + 12}px)`; tipT = setTimeout(() => { tip.hidden = true; }, 6000); }
  });
  const u_tip = o => o?.userData.tip?.(ray.intersectObject(o, false)[0]?.point) ?? null;
  let tipT = 0;                                        // a tooltip never outlives its pointer: it also goes after 6 s without a move
  canvas.addEventListener('pointerleave', () => { tip.hidden = true; clearTimeout(tipT); heatHover(null); });
  canvas.addEventListener('dblclick', e => {
    if (performance.now() - enteredAt < 700) return;
    if (st.view.level === 'component' && performance.now() - compOpenAt < 900) return frameView(DIRC.clone());      // the second press stopped the flight the first one started
    const p = parseId(hit(e)?.userData.oid);
    if (p?.kind === 'mod' && !e.altKey) { store.select(`mod:${p.layer}:${p.path}`); setLevel('component'); }
    else if (visOpenK != null && visOpenBox && performance.now() - visOpenAt < 900) frameBox(visOpenBox, DIRC.clone());
    else recentre(hitPoint(e));                // anything else (sphere, line, empty floor): orbit around that point
  });
  labelsEl.addEventListener('click', e => { if (e.target.closest('[data-load]')) return store.emit('openTool', {name: 'load_model', inputs: {}}); if (justEntered(e)) return; const lay = st.view.level === 'model' && e.target.closest('.lay[data-oid^="resid:"]'); if (lay) return enterLayer(parseId(lay.dataset.oid).layer); const n = e.target.closest('[data-oid]'); if (n) { holdTrace(layerOfOid(n.dataset.oid)); st.headHint = n.dataset.head != null ? {layer: +n.dataset.oid.split(':')[1], head: +n.dataset.head} : null; st.expertHint = n.dataset.expert != null ? +n.dataset.expert : null; const vp = parseId(n.dataset.oid); if (vp?.kind === 'vis') { pickedInScene = true; store.select(n.dataset.oid); pickedInScene = false; visClick(vp); visPanelFocus(vp.vl); } else store.select(n.dataset.oid); if (n.dataset.close) setLevel('layer'); } });
  labelsEl.addEventListener('dblclick', e => { const n = e.target.closest('[data-oid^="mod:"]'); if (n) setLevel('component'); });

  // wheel: smooth dolly towards / away from the point under the cursor (every view). Sideways (deltaX) scrolling is ignored, so a trackpad swipe never pans.
  // alt+wheel slides along the layers (accumulated so trackpads work).
  let acc = 0, zoomPend = 0, zoomP = null, zoomRaf = 0;
  const ZMIN = 2, ZMAX = 3000;
  function zoomTick() {
    zoomRaf = 0;
    if (tween) { zoomPend = 0; return; }
    const step = Math.abs(zoomPend) < 1e-3 ? zoomPend : zoomPend * .22;
    zoomPend -= step;
    const d = camera.position.distanceTo(controls.target);
    let k = Math.exp(step);
    k = Math.max(ZMIN / d, Math.min(ZMAX / d, k));
    if (zoomP && Math.abs(k - 1) > 1e-6) {                       // scale the whole rig about the cursor's point: it stays under the cursor
      camera.position.sub(zoomP).multiplyScalar(k).add(zoomP);
      controls.target.sub(zoomP).multiplyScalar(k).add(zoomP);
      controls.update(); requestRender();
    }
    if (Math.abs(zoomPend) > 1e-4) zoomRaf = requestAnimationFrame(zoomTick); else zoomPend = 0;
  }
  window.addEventListener('wheel', e => { if (e.target !== canvas) { zoomPend = 0; tip.hidden = true; } }, {capture: true, passive: true});   // a wheel over a window / panel never zooms the scene (and ends the glide of the last zoom)
  canvas.addEventListener('wheel', e => {
    if (e.target !== canvas) return;
    tip.hidden = true;
    e.preventDefault();
    if (!e.altKey || e.ctrlKey || st.view.level === 'model') userCam();      // any wheel over the scene cancels a fly-to and blocks stale auto-framing
    let dy = e.deltaMode === 1 ? e.deltaY * 33.4 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
    if (e.altKey && !e.ctrlKey && st.view.level !== 'model') {
      acc += dy;
      const steps = Math.trunc(acc / 100); if (!steps) return;
      acc -= steps * 100;
      const v = st.view;
      if (v.level === 'component' && v.focus) goLayer(v.focus.layer + steps);
      else setView({first: v.first + steps});
      return;
    }
    if (!dy || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;   // a sideways swipe: do nothing
    dy = Math.max(-240, Math.min(240, dy)) * (e.ctrlKey ? 5 : 1);   // ctrl + wheel is a trackpad pinch: its deltas are small
    const p = hitPoint(e), dist = camera.position.distanceTo(controls.target);
    zoomP = p && p.distanceTo(camera.position) < dist * 6 ? p : controls.target.clone();
    zoomPend += dy * .0016;
    if (!zoomRaf) zoomRaf = requestAnimationFrame(zoomTick);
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
      userCam(); controls.target.add(mv); camera.position.add(mv); controls.update(); requestRender();
    }
    else if (e.key === 'Escape') escapeScene(e);
  });
  function escapeScene(e) {
    if (legend.open) { e.preventDefault(); legend.toggle(false); }
    else if (store.partsEscape?.()) e.preventDefault();
    else if (gsel || focusSel != null) { e.preventDefault(); gsel = null; focusSel = null; build(); }
    else if (visOpenK != null) { e.preventDefault(); setVisOpen(visSub != null ? visOpenK : null); }      // like component -> layer -> model: one step out per press
    else if (st.view.level === 'component') { e.preventDefault(); setLevel('layer'); }
  }
  // after a click in the 3D scene nothing has the focus: Escape still folds the open block (window: runs after a focused inspector window has had it)
  window.addEventListener('keydown', e => { if (e.key === 'Escape' && !e.defaultPrevented && document.activeElement === document.body && !document.querySelector('.dialog-back')) escapeScene(e); });
  window.addEventListener('keydown', e => { if (e.key === '?' && !e.defaultPrevented && !e.target.closest?.('input,select,textarea,[contenteditable]') && !document.querySelector('.dialog-back')) { e.preventDefault(); legend.toggle(); } });
  const labelX = n => labels.find(l => l.node === n)?.x ?? 0;
  labelsEl.addEventListener('focusin', e => {          // roving tab stop: the focused label is the scene's one tab stop
    const n = e.target.closest('[data-oid]'); if (!n) return;
    labelsEl.querySelectorAll('[tabindex="0"]').forEach(x => { if (x !== n) x.tabIndex = -1; }); n.tabIndex = 0;
  });

  function reset() { store.partsFold?.(); if (visOpenK != null) { visOpenK = null; visSub = null; build(); } setView({level: 'model', first: 0, span: defSpan(), focus: null}); frameView(homeDir()); }


  // ---------- "see through": blocks -> neuron activity images -> weight images -> blocks (top-bar button #btn-see)
  const SEE = ['blocks', 'neurons', 'weights'];
  let seeMode = 0, actData = null, actLoading = false; const wCache = {};
  const seeBtn = document.getElementById('btn-see');
  function imgTexture(vals, w, h, absmax, fixed = false) {
    const tex = new THREE.CanvasTexture(imgCanvas(vals, w, h, absmax, fixed)); tex.magFilter = THREE.NearestFilter; tex.colorSpace = THREE.SRGBColorSpace; return tex;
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
        if (!wCache[key]) { const d = await api(`/api/model/tensor_img?name=${pname}&maxpx=96&mode=mean${q}`); wCache[key] = imgTexture(unb64(d.b64, d.h * d.w), d.w, d.h, d.vscale ?? d.scale ?? d.absmax, d.scale != null); }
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
  function seeTex(m, tex) {            // an image on a block: undo the cell tiling of its UVs, no emissive wash
    const uv = m.geometry.attributes.uv, b = m.userData.uvBase;
    if (b && uv.array !== b) {
      uv.array.set(b); uv.needsUpdate = true;
      const g = m.geometry.parameters, f = g?.depth ? Math.min(1, g.width / g.depth) : 1;      // the faces across the stream are the picture (first 8 corners); the thin side faces show a strip of it at the same
      if (m.geometry.type === 'BoxGeometry' && uv.count === 24 && f < 1) for (let i = 8; i < 24; i++) uv.setX(i, uv.getX(i) * f);      // pixel size: the whole picture squeezed into them averaged out to pink
    }
    // self-lit: the plate is lit glass (62% opaque), which left the image as a faint haze. Show the picture as emissive instead, so it is as bright as its pixels at any angle.
    const mt = m.material; mt.map = null; mt.color.set(0x050505); mt.emissiveMap = tex; mt.emissive?.set(0xffffff); mt.emissiveIntensity = 1.15;
    mt.transparent = true; mt.opacity = .97; mt.depthWrite = true; mt.needsUpdate = true;
  }
  function visParam(o, m) {              // {name: the real parameter, head?, hd?} a vision block / part / the projector shows in "weights" mode, from the structure's vision.layers_path
    const vs = st.structure?.vision; if (!vs) return null;
    if (o === 'vproj') {
      const pj = vs.projector, c = (pj?.children || []).find(weightKey);
      if (vs.projector_weight) return {name: vs.projector_weight};            // its first matrix (InternVL / Qwen-VL list a norm first, or nest the linears)
      return c ? {name: `${pj.name}.${c.name}.${weightKey(c)}`} : pj?.params?.weight ? {name: `${pj.name}.weight`} : null;
    }
    const pp = parseId(o); if (!pp || !(pp.vl >= 0 && pp.vl < visBlocks()) || !vs.layers_path) return null;
    const flat = []; (function walk(ns) { for (const n of ns) { flat.push(n); walk(n.children || []); } })(vs.modules || []);
    let node = pp.path ? flat.find(n => n.name === pp.path) : (vs.modules || []).find(n => n.kind === 'mlp');
    const main = n => weightKey(n) ? n : (n?.children || []).find(c => weightKey(c) && /q_proj|qkv|query|fc1|up/.test(c.name)) ?? (n?.children || []).find(weightKey);
    node = main(node) ?? (pp.path?.includes('.') ? main(flat.find(n => n.name === pp.path.split('.')[0])) : null);   // an activation box shows its module's main weight
    if (!weightKey(node)) return null;
    const hd = vs.head_dim || (vs.d && visHeads(vs) ? Math.round(vs.d / visHeads(vs)) : 0);        // Gemma 4: not width / heads
    return {name: `${vs.layers_path}.${pp.vl}.${node.name}.${weightKey(node)}`, head: m.userData.vhead != null && hd && /q_proj$|query$|qkv$/.test(node.name) ? m.userData.vhead : null, hd};
  }
  async function seeFile(m, o, myBuild) {      // view-only files and image transformers: weights only
    const p = parseId(o); if (seeMode !== 2 || p?.kind !== 'mod') return;
    let name = fileWeight(p.layer, p.path), rows = ''; if (!name) return;
    const head = m.userData.head, hd = st.structure?.head_dim;           // a head box: its own rows of the projection
    if (head != null && hd) rows = `&r0=${head * hd}&rows=${hd}&cols=0`;
    const key = name + rows;
    if (wCache[key] === undefined) {
      try { const d = await api(`/api/model/tensor_img?name=${encodeURIComponent(name)}&maxpx=96&mode=mean${rows}`); wCache[key] = imgTexture(unb64(d.b64, d.h * d.w), d.w, d.h, d.vscale ?? d.scale ?? d.absmax, d.scale != null); }
      catch (e) { wCache[key] = null; }                 // a format that cannot be read: the box stays plain
    }
    if (world !== myBuild || !wCache[key]) return;
    seeTex(m, wCache[key]); m.material.needsUpdate = true; requestRender();
  }
  async function seeVis(m, o, myBuild) {
    if (seeMode !== 2) return;
    const q = visParam(o, m); if (!q) return;
    const key = q.head != null ? `${q.name}#${q.head}` : q.name;
    if (!wCache[key]) {
      try {
        const d = await api(`/api/model/tensor_img?name=${q.name}&maxpx=96&mode=mean${q.head != null ? `&r0=${q.head * q.hd}&rows=${q.hd}&cols=0` : ''}`);
        wCache[key] = imgTexture(unb64(d.b64, d.h * d.w), d.w, d.h, d.vscale ?? d.scale ?? d.absmax, d.scale != null);
      } catch (e) { return; }
    }
    if (world !== myBuild) return; seeTex(m, wCache[key]); m.material.needsUpdate = true; requestRender();
  }
  // the vision blocks' neuron images (mode 1): one tower run for the active image, asked for once the text images are on screen
  let visAct = null, visNoImg = false;                      // {key, data, tex: texture per part}
  const visActKey = () => `${st.model?.source}|${st.model?.image_version}|${JSON.stringify(st.loraState || [])}|${(st.stack || []).map(i => `${i.id}${i.enabled}`).join()}`;
  function visActTex(A, m) {             // a closed block / MLP part: the neurons; an attention part: the head inputs (a head box: its own head); vproj: its output
    const o = m.userData.oid || '';
    let key = 'proj', d = A.data.proj, head = null;
    if (o !== 'vproj') {
      const pp = parseId(o); if (pp?.kind !== 'vis') return null;
      let site = 'vis_mlp_neurons';
      if (pp.path) {
        const kind = (st.structure?.vision?.modules || []).find(x => x.name === pp.path.split('.')[0])?.kind;
        if (kind === 'attn') site = 'vis_attn_heads'; else if (kind !== 'mlp') return null;      // norms: as the text side, nothing in this mode
      }
      head = m.userData.vhead ?? null; d = A.data.layers[pp.vl]?.[site]; key = `${pp.vl}|${site}|${head ?? ''}`;
    }
    if (!d) return null;
    if (!A.tex[key]) {
      let vals = unb64(d.b64, d.n), mx = d.absmax;
      if (head != null && head < d.n_heads) { vals = vals.slice(head * d.head_dim, (head + 1) * d.head_dim); mx = Math.max(1e-6, ...vals.map(Math.abs)); }
      A.tex[key] = imgTexture(vals, ...dims2(vals.length), mx);
    }
    return A.tex[key];
  }
  function paintVisAct() {
    const A = visAct; if (seeMode !== 1 || !A?.data || A.key !== visActKey()) return;
    for (const m of pick) { const tex = m.userData.proxy ? null : visActTex(A, m); if (tex) seeTex(m, tex); }
    requestRender();
  }
  function loadVisAct(repaint) {
    if (seeMode !== 1 || !visBlocks() || !pick.some(m => /^(vis:|vproj$)/.test(m.userData.oid || ''))) return;
    if (!st.model?.image) {
      if (!visNoImg) { visNoImg = true; toast('the vision blocks need an image for their neuron images: set one (tool set_image)'); }
      return;
    }
    const key = visActKey();
    if (visAct?.key === key) return repaint ? paintVisAct() : undefined;
    const A = visAct = {key, data: null, tex: {}};
    toast('running the vision encoder once for its neuron images…');
    api('/api/model/vis_act_img').then(d => { if (visAct !== A) return; A.data = d; paintVisAct(); }).catch(e => { if (visAct === A) toast(e.message, 'err'); });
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
    // nearest to the camera first: each image is one request, and in list order the vision blocks waited behind every text layer
    const wp = new THREE.Vector3(), near = pick.map(m => [m, m.getWorldPosition(wp).distanceTo(camera.position)]).sort((x, y) => x[1] - y[1]);
    for (const [m] of near) {
      const o = m.userData.oid || ''; if (m.userData.proxy) continue;
      if (noRun()) { await seeFile(m, o, myBuild); if (world !== myBuild) return; continue; }
      if (o.startsWith('vis:') || o === 'vproj') { await seeVis(m, o, myBuild); if (world !== myBuild) return; continue; }       // the vision column: weights here, neuron images below
      if (!o.startsWith('mod:')) continue;
      const [, L, nm] = o.split(':'), moeNode = st.structure?.layers?.[+L]?.modules?.find(x => x.moe && (nm === x.name || nm.startsWith(x.name + '.')))?.moe,
        kind = nm.startsWith('self_attn') ? 'attn' : (nm.startsWith('mlp') || moeNode) ? 'mlp' : /norm/.test(nm) ? 'norm' : (nm === PLE || /^per_layer_(input_gate|projection)$/.test(nm)) ? 'ple' : null; if (!kind || (kind === 'ple' && seeMode !== 2)) continue;
      if (kind === 'norm') {                                        // a norm weight is a 2048-vector: drawn as the squarest grid (32 x 64)
        if (seeMode !== 2) continue;
        const pname = `model.layers.${L}.${nm}.weight`;
        if (!wCache[pname]) { try { const d = await api(`/api/model/tensor_img?name=${pname}&maxpx=96&mode=mean`); wCache[pname] = imgTexture(unb64(d.b64, d.h * d.w), d.w, d.h, d.vscale ?? d.scale ?? d.absmax, d.scale != null); } catch (e) { continue; } }
        if (world !== myBuild) return; seeTex(m, wCache[pname]); m.material.needsUpdate = true; requestRender(); continue;
      }
      if (moeNode && (seeMode === 2 || (seeMode === 1 && (m.userData.expert != null || m.userData.router)))) {
        const tex = await moeTexture(m, +L, nm, moeNode); if (world !== myBuild) return;
        if (tex) { seeTex(m, tex); if (m.userData.expert != null) m.material.setValues({transparent: true, opacity: m.userData.chosen ? 1 : .8}); m.material.needsUpdate = true; requestRender(); }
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
        const own = kind === 'ple' ? (nm === PLE ? 'per_layer_input_gate' : nm) : nm.includes('_proj') ? nm : kind === 'attn' ? 'self_attn.q_proj' : 'mlp.up_proj';
        const pname = `model.layers.${L}.${own}.weight`, key = isHead ? `${pname}#${h}` : pname;
        if (!wCache[key]) {
          try {
            const q = isHead ? `&r0=${h * hd}&rows=${hd}&cols=0` : '';
            const d = await api(`/api/model/tensor_img?name=${pname}&maxpx=96&mode=mean${q}`); wCache[key] = imgTexture(unb64(d.b64, d.h * d.w), d.w, d.h, d.vscale ?? d.scale ?? d.absmax, d.scale != null);
          } catch (e) { continue; }
        }
        tex = wCache[key];
      }
      if (world !== myBuild || !tex) { if (world !== myBuild) return; continue; }
      seeTex(m, tex); m.material.needsUpdate = true; requestRender();
    }
    if (seeMode === 1 && actData) loadVisAct(true);
  }
  // model view -> Layer view: stay on the layers the user is at (under the camera if they moved it, else the selected one, else the last range), never back to L0
  function lookedAtFirst() {
    const half = spanOf() >> 1, moved = !homePose || (tween ? tween.b.p : camera.position).distanceTo(homePose) >= 1;
    if (!moved || !slabs.length) { const L = layersOfSel(st.selection)[0]; return L != null ? L - half : st.view.first; }
    return lookedAt();
  }
  function lookedAt() {                  // the first layer of the range under the camera
    const x = (tween ? tween.b.t : controls.target).x;
    return slabs.reduce((best, m, L) => Math.abs(m.position.x - x) < Math.abs(slabs[best].position.x - x) ? L : best, 0) - (spanOf() >> 1);
  }
  seeBtn?.addEventListener('click', () => {
    if (hasUnits(st.structure)) return;
    seeMode = noRun() ? (seeMode ? 0 : 2) : (seeMode + 1) % 3; if (seeMode === 1) { actData = null; visNoImg = false; if (!visAct?.data) visAct = null; }
    const atVision = visOpenK != null || ['vis', 'vproj'].includes(parseId(st.selection)?.kind);      // the vision blocks are drawn alike in both levels
    if (seeMode && st.view.level === 'model' && !atVision) { setView({level: 'layer', first: lookedAtFirst()}); toast('see through works on the detailed blocks: switched to Layer view'); }
    build();
  });

  // ---------- residual stream as matrix tiles above every layer (top-bar "Residuals" eye). The prompt is the latest run's prompt, so it follows logit lens / generate.
  const residBtn = document.getElementById('btn-resid');
  let residOn = localStorage.getItem('wb.ui.resid') === '1', residData = null, residKey = '', residBusy = false;
  const doneId = () => (st.runs || []).find(x => x.status === 'done')?.id ?? 0;       // a run that is still running must not count: it would be cached before it finishes
  async function residPrompt() {
    for (const r of (st.runs || []).filter(x => x.status === 'done').slice(0, 8)) {
      try {
        const d = await api(`/api/runs/${r.id}`), p = d.inputs?.prompt ?? d.inputs?.prompt_a;
        if (typeof p !== 'string' || !p.trim()) continue;
        if (p.includes('<image>') && !st.model?.image) continue;               // a picture prompt from before the model was switched / the image cleared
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
  // ---------- vision residuals (vision-language models): per vision state (emb, V0..Vn-1, proj) a patch-norm map (R x C, colour clipped at p99) + one patch's d-vector in the 64-wide grid style of the LM tiles
  // /api/model/vis_resid runs only the vision tower on the active image. It is drawn as a docked 2D DOM panel (bottom-left of the scene): a scrolling row of small crisp canvases and one larger vector canvas.
  // A click on a cell of a map (or the wb:showpatch event) picks the patch whose vector is drawn; hovering a map glows that block in 3D and switches the vector view to it.
  let visResid = {ctx: '', key: '', data: null, patch: null, busy: false, errKey: ''}, visPan = null, visPanSeen = null;
  const unf32 = (b64, n) => { const bin = atob(b64), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer, 0, n); };
  const VR_SZ = 72;                                           // css px of the longer side of a map canvas
  const visTagOf = idx => idx < 0 ? 'emb' : idx >= visBlocks() ? 'proj' : `V${idx}`;
  function visPanel() {
    if (visPan) return visPan;
    const root = document.createElement('div'); root.className = 'sc-vres'; root.hidden = true;
    root.innerHTML = `<div class="svr-h"><button type="button" class="svr-t" aria-expanded="true" title="Collapse / expand the vision residual maps"><span class="svr-c">▾</span> Vision residuals</button><span class="svr-sub"></span></div>` +
      `<div class="svr-b"><div class="svr-row" role="list" aria-label="patch-norm map per vision state"></div><figure class="svr-vec" hidden><canvas width="64" height="18"></canvas><figcaption></figcaption></figure></div>`;
    el.append(root);
    const P = visPan = {root, row: root.querySelector('.svr-row'), sub: root.querySelector('.svr-sub'), vec: root.querySelector('.svr-vec'), vcv: root.querySelector('.svr-vec canvas'), vcap: root.querySelector('figcaption'),
      items: [], d: null, pk: '', focus: null, hover: null, collapsed: localStorage.getItem('wb.ui.visresid') === '1', cell: ''};
    const fold = () => { root.classList.toggle('col', P.collapsed); const b = root.querySelector('.svr-t'); b.setAttribute('aria-expanded', String(!P.collapsed)); b.querySelector('.svr-c').textContent = P.collapsed ? '▸' : '▾'; if (P.collapsed) visHotSet(null); visPanPlace(); };
    root.querySelector('.svr-t').onclick = () => { P.collapsed = !P.collapsed; localStorage.setItem('wb.ui.visresid', P.collapsed ? '1' : '0'); fold(); };
    P.fold = fold; fold();
    const cellOf = (e, it) => { const rc = it.cv.getBoundingClientRect(), [R, Cc] = it.q.grid; return [Math.max(0, Math.min(R - 1, Math.floor((e.clientY - rc.top) / rc.height * R))), Math.max(0, Math.min(Cc - 1, Math.floor((e.clientX - rc.left) / rc.width * Cc)))]; };
    const itemOf = e => { const f = e.target.closest?.('.svr-f'); return f ? P.items.find(i => i.fig === f) : null; };
    P.row.addEventListener('mousemove', e => {
      const it = itemOf(e); if (!it) return;
      if (P.hover !== it.q.idx) { P.hover = it.q.idx; visHotSet(it.q.idx); if (visResid.vecIdx !== it.q.idx) { visResid.vecIdx = it.q.idx; visVecDraw(); } }
      if (e.target !== it.cv) return;
      const [r, c] = cellOf(e, it), k = `${it.q.idx}:${r},${c}`; if (k === P.cell) return; P.cell = k;
      it.cv.title = `${it.q.tag} · cell (${r},${c}) · |x| ${(it.vals[r * it.q.grid[1] + c] || 0).toFixed(1)} · click to pick this patch`;
    });
    P.row.addEventListener('mouseleave', () => { P.hover = null; P.cell = ''; visHotSet(null); if (P.focus != null && visResid.vecIdx !== P.focus) { visResid.vecIdx = P.focus; visVecDraw(); } });      // hovering only previews: back to the clicked map
    P.row.addEventListener('click', e => {
      const it = itemOf(e); if (!it || e.target !== it.cv) return;
      P.focus = visResid.vecIdx = it.q.idx; for (const i of P.items) i.fig.classList.toggle('on', i === it); visVecDraw();      // the clicked map stays outlined and its vector stays on the right
      const [r, c] = cellOf(e, it), g = visResid.data?.grid, [R, Cc] = it.q.grid;
      if (g && (R !== g[0] || Cc !== g[1])) setVisPatch(Math.floor((r + .5) * g[0] / R), Math.floor((c + .5) * g[1] / Cc)); else setVisPatch(r, c);
      markPickedPatch(...visResid.patch);
    });
    try { new ResizeObserver(() => { visPanPlace(); keepHome(); }).observe(root); } catch (e) { /* no ResizeObserver: framed on the next Home */ }
    return P;
  }
  const keepHome = () => { if (st.view.level === 'model' && homePose && (tween ? tween.b.p : camera.position).distanceTo(homePose) < 1) frameView(); };     // the whole-model framing follows the free space, unless the user moved the camera
  function visPanPlace() {
    if (!visPan) return;
    const b = note.hidden ? 12 : 12 + note.offsetHeight + 6, on = !visPan.root.hidden;
    visPan.root.style.bottom = `${b}px`;
    el.classList.toggle('has-vres', on); playEl.style.bottom = `${on ? b + visPan.root.offsetHeight + 8 : b}px`;       // same corner: the player sits on top of the maps, its card gives way to them
  }
  try { new ResizeObserver(visPanPlace).observe(note); } catch (e) { /* no ResizeObserver: placed on every update */ }
  function hideVisPanel() { if (!visPan) return; visPan.root.hidden = true; visHotSet(null); }
  // the state under the pointer glows in 3D: its block (or the projector) gets the selection outline + a brighter emission, put back when the pointer leaves
  const visHot = new Map(); let visHotIdx = null, visHotWorld = null;
  function visHotSet(idx) {
    for (const [m, v] of visHot) if (m.material && visHotWorld === world) m.material.emissiveIntensity = v;
    visHot.clear(); visHotIdx = idx; visHotWorld = world;
    if (idx == null || idx < 0) { markSelection(); return; }
    markSelection();
    for (const m of visMeshes(idx)) {
      m.userData.edges?.material.color.set(C.accent).multiplyScalar(2);
      if (m.material?.emissive) { visHot.set(m, m.material.emissiveIntensity); m.material.emissiveIntensity = Math.max(m.material.emissiveIntensity, 2.2); }
    }
    requestRender();
  }
  function visMapDraw(it, p) {                              // sequential blue -> gold, clipped at p99; the chosen patch gets a white frame
    const q = it.q, [R, Cc] = q.grid, s = VR_SZ / Math.max(R, Cc), dpr = Math.min(2, window.devicePixelRatio || 1), W = Math.max(1, Math.round(Cc * s * dpr)), H = Math.max(1, Math.round(R * s * dpr)), cv = it.cv;
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; cv.style.width = `${Cc * s}px`; cv.style.height = `${R * s}px`; }
    const x = cv.getContext('2d'), p99 = q.ent.p99 || 1, vals = it.vals;
    for (let i = 0; i < R; i++) { const y0 = Math.floor(i * H / R), y1 = Math.floor((i + 1) * H / R);
      for (let j = 0; j < Cc; j++) { const c = rewCol(Math.pow(Math.min(1, (vals[i * Cc + j] || 0) / p99), .8)), x0 = Math.floor(j * W / Cc), x1 = Math.floor((j + 1) * W / Cc);
        x.fillStyle = `rgb(${c.r * 255 | 0},${c.g * 255 | 0},${c.b * 255 | 0})`; x.fillRect(x0, y0, Math.max(1, x1 - x0), Math.max(1, y1 - y0)); } }
    const g = visResid.data?.grid;
    if (p && g) {
      const r = q.grid[0] === g[0] ? p[0] : Math.floor(p[0] * R / g[0]), c = q.grid[1] === g[1] ? p[1] : Math.floor(p[1] * Cc / g[1]), lw = Math.max(1, Math.round(1.5 * dpr));
      // fine grids have cells of 1-2 px (48x48 in 72 px): the frame then keeps a readable size, centred on the cell and inside the map
      const fw = Math.max(W / Cc, 9 * dpr), fh = Math.max(H / R, 9 * dpr), fx = Math.max(0, Math.min(W - fw, (c + .5) * W / Cc - fw / 2)), fy = Math.max(0, Math.min(H - fh, (r + .5) * H / R - fh / 2));
      x.lineWidth = lw + 2; x.strokeStyle = 'rgba(0,0,0,.8)'; x.strokeRect(fx + lw / 2 + 1, fy + lw / 2 + 1, fw - lw - 2, fh - lw - 2);
      x.lineWidth = lw; x.strokeStyle = '#ffffff'; x.strokeRect(fx + lw / 2 + 1, fy + lw / 2 + 1, fw - lw - 2, fh - lw - 2);
    }
  }
  function visVecDraw() {                                    // the one larger vector view: the chosen patch's d values at the hovered / last block, 64 wide, like the LM tiles
    const P = visPan, d = visResid.data; if (!P || !d) return;
    const n = visBlocks(), want = visResid.vecIdx != null && P.items.some(i => i.q.idx === visResid.vecIdx) ? visResid.vecIdx : (P.items.filter(i => i.q.vec).pop()?.q.idx ?? -1);
    const vec = want < 0 ? d.embed_vector : want >= n ? d.proj_vector : d.vectors?.[want];
    visResid.vecIdx = want;
    P.vec.hidden = !P.items.some(i => i.q.vec);
    if (P.vec.hidden) return;
    if (!vec) { P.vcap.textContent = `${visTagOf(want)} · no vector for this state`; P.vcv.getContext('2d').clearRect(0, 0, P.vcv.width, P.vcv.height); return; }
    const rows = Math.ceil(vec.d / 64), cell = rows > 40 ? 2 : 3, cv = P.vcv;
    cv.width = 64; cv.height = rows; cv.style.width = `${64 * cell}px`; cv.style.height = `${rows * cell}px`;
    cv.getContext('2d').drawImage(imgCanvas(unf32(vec.b64, vec.d), 64, rows, vec.p99), 0, 0);
    const V = visResid, wait = V.patch && d.patch && V.patch.join() !== d.patch.join() && !V.errKey.endsWith(`|${V.patch.join(',')}`);      // another patch was picked, its vectors are on the way
    cv.style.opacity = wait ? '.35' : '';
    P.vcap.textContent = wait ? `${visTagOf(want)} · loading patch (${V.patch.join(',')})…` : `${visTagOf(want)} · patch (${vec.patch?.join(',') ?? '?'}) · |x| ${vec.norm.toFixed(1)}`;
    P.vcap.title = 'patch vector of that state (64-wide grid, blue = +, orange = −)';
  }
  function visPanelUpdate() {
    const V = visResid, d = V.data, P = visPanel();
    visPanPlace();
    if (!d) { P.d = null; P.items = []; P.row.textContent = ''; P.vec.hidden = true; P.sub.textContent = V.busy ? 'loading…' : ''; P.root.hidden = !V.busy; return; }
    P.root.hidden = false;
    const n = visBlocks(), pat = V.patch || d.patch, pk = pat ? pat.join(',') : '', [R, Cc] = d.grid;
    if (P.d !== d) {                                          // new data: the figures are rebuilt (the scroll position stays)
      const sl = P.row.scrollLeft; P.d = d; P.pk = null; P.row.textContent = ''; P.items = [];
      const sts = [];
      if (d.embed) sts.push({idx: -1, tag: 'emb', name: 'vision embeddings', ent: d.embed, vec: d.embed_vector, grid: d.grid});
      for (let i = 0; i < n; i++) if (d.blocks[i]) sts.push({idx: i, tag: `V${i}`, name: `vision block ${i}`, ent: d.blocks[i], vec: d.vectors?.[i], grid: d.grid});
      if (d.proj) sts.push({idx: n, tag: 'proj', name: 'projector', ent: d.proj, vec: d.proj_vector, grid: d.proj_grid || d.grid});
      for (const q of sts) {
        const fig = document.createElement('figure'), cv = document.createElement('canvas'), cap = document.createElement('figcaption');
        fig.className = 'svr-f'; fig.setAttribute('role', 'listitem'); fig.dataset.idx = q.idx; cap.textContent = `${q.tag} · |x| ${q.ent.mean.toFixed(0)}`;
        cv.setAttribute('aria-label', `${q.name} patch-norm map ${q.grid[0]}×${q.grid[1]}, mean ${q.ent.mean.toFixed(1)}, p99 ${q.ent.p99.toFixed(1)}; click a cell to pick that patch`);
        fig.append(cv, cap); P.row.append(fig); P.items.push({q, fig, cv, vals: unf32(q.ent.norm_map_b64, q.grid[0] * q.grid[1])});
      }
      P.row.scrollLeft = sl;
    }
    if (P.pk !== pk) { P.pk = pk; for (const it of P.items) visMapDraw(it, pat); }
    for (const it of P.items) it.fig.classList.toggle('on', it.q.idx === P.focus);
    const how = V.patch || d.patch_user ? 'picked' : (d.patch_basis || '').split(' (')[0];
    P.sub.textContent = `· patch-norm per block (${R}×${Cc}) · colour clipped at p99 · patch (${pat ? pat.join(',') : '?'}) [${how}]${d.grid_note ? ' · ' + d.grid_note : ''}`;
    P.sub.title = P.sub.textContent;
    visVecDraw();
    if (visHotIdx != null && visHotWorld !== world) visHotSet(visHotIdx);       // the world was rebuilt under a hover: the glow goes on the new block
  }
  function visPanelFocus(idx) {                              // a click on a 3D vision block / the projector: its map scrolls into view and is outlined, the vector view follows
    const P = visPan; if (!P || P.root.hidden || P.collapsed) return;
    const it = P.items.find(i => i.q.idx === idx); if (!it) return;
    P.focus = idx; for (const i of P.items) i.fig.classList.toggle('on', i === it);
    const row = P.row; row.scrollTo({left: Math.max(0, it.fig.offsetLeft - (row.clientWidth - it.fig.offsetWidth) / 2), behavior: 'smooth'});
    visResid.vecIdx = idx; visVecDraw();
  }
  function setVisPatch(r, c) {
    const g = visResid.data?.grid; if (g) { r = Math.max(0, Math.min(g[0] - 1, r)); c = Math.max(0, Math.min(g[1] - 1, c)); }
    if (visResid.patch && visResid.patch[0] === r && visResid.patch[1] === c) return;
    visResid.patch = [r, c]; visPanelUpdate(); applyVisResid();           // the frames move at once; the vectors follow the new answer
  }
  function applyVisResid() {
    if (!residOn || !visBlocks() || !st.model?.image || !st.structure) return hideVisPanel();
    const ctx = `${st.model?.image_version ?? st.structure?.vision?.image_version ?? 0}|${st.structure?.model?.source ?? ''}`;
    if (visResid.ctx !== ctx) { visResid = {ctx, key: '', data: null, patch: null, busy: false, errKey: ''}; if (visPan) { visPan.d = null; visPan.focus = null; } }       // another image / model: the old patch and maps go
    const V = visResid, base = `${ctx}|${(st.stack || []).map(i => `${i.id}${i.enabled}`).join()}|${JSON.stringify(st.loraState)}`, key = `${base}|${V.patch ? V.patch.join(',') : ''}`;
    if (V.data && V.key === key) return visPanelUpdate();
    if (V.data && V.key.startsWith(base + '|')) visPanelUpdate();                // only the patch changed: keep the old maps on screen until the new answer comes
    if (V.busy || V.errKey === key) return;
    V.busy = true; if (!V.data) visPanelUpdate();
    api(`/api/model/vis_resid?patch=${V.patch ? V.patch.join(',') : ''}`).then(d => { V.busy = false; if (visResid !== V || !residOn) return; V.data = d; V.key = key; visPanelUpdate(); if (V.patch && `${base}|${V.patch.join(',')}` !== key) applyVisResid(); })
      .catch(e => { V.busy = false; V.errKey = key; if (visResid === V) { toast(`vision residuals: ${e.message}`, 'err'); visPanelUpdate(); } });
  }
  window.addEventListener('wb:showpatch', ev => {            // a result row's "show" box: also pick that patch for the vision residual vectors
    const q = ev.detail || {}, r = +q.r0, c = +q.c0, g = visResid.data?.grid;
    if (!residOn || !visBlocks() || ![r, c].every(Number.isFinite) || (g && q.rows && q.cols && (+q.rows !== g[0] || +q.cols !== g[1]))) return;
    setVisPatch(r, c);
  });
  async function applyResid() {
    if (residBtn) { residBtn.setAttribute('aria-pressed', String(residOn)); residBtn.textContent = `Residuals: ${residOn ? 'on' : 'off'}`; }
    if ((dit() ? residBtn?.disabled : noRun()) && residBtn) { residBtn.textContent = 'Residuals: off'; residBtn.setAttribute('aria-pressed', 'false'); }
    if (dit()) { stopResid(); residBar.hidden = true; hideVisPanel(); return ditResid(); }
    if (!residOn || noRun()) { stopResid(); residBar.hidden = true; hideVisPanel(); return; }
    if (!st.structure || !nL()) { hideVisPanel(); return; }
    applyVisResid();                                                         // the vision encoder's own residuals (own fetch: never holds up the language-model tiles)
    const myBuild = world, key = `${doneId()}|${(st.stack || []).map(i => `${i.id}${i.enabled}`).join()}|${JSON.stringify(st.loraState)}`;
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
      residTile(l.index, unb64(e.b64, e.n * d.pos.length).subarray(residStep * e.n, (residStep + 1) * e.n), e.n, e.p99, e.norms[residStep]);
    }
    label(new THREE.Vector3(-4, STREAM.y + 5, 0), `residual stream (${Math.ceil((d.layers[0]?.n || 2048) / 64)}×64 grid of the ${d.layers[0]?.n || 2048} values) at "${tok.trim() || '␣'}" (${residStep === 0 ? 'last prompt token' : `generated token ${residStep}`}) · ${d.from} · colour clipped at the 99th percentile`, {cls: 'wire', clamp: true, prio: 4, ks: [0, 2, 4, 6, 8], when: lv => lv !== 'model'});
    residControls(); requestRender();
    if (bay && world === myBuild) { applyLevel(); collectShift(); openApply(); }     // applyLevel first: collectShift records each object's visibility, and the trough etc. must already be hidden/shown for this level     // tiles that arrived after the build must slide with the split too
  }
  /** The stream after layer L at one token, as a matrix: in the layer and component views after the block, in the model view on its plate. */
  function residTile(L, vals, n, p99, norm) {
    const tex = imgTexture(vals, 64, Math.ceil(n / 64), p99);
    const lay = layout[L], tm = new THREE.MeshBasicMaterial({map: tex, side: THREE.DoubleSide, transparent: true, opacity: .92, depthWrite: false});
    const tile = new THREE.Mesh(new THREE.PlaneGeometry(6.4, 3.2), tm); tile.rotation.y = Math.PI / 2; tile.position.set(lay.x1 - .25, STREAM.y, 0); tile.renderOrder = 5; world.add(tile); detail.push(tile); tile.visible = st.view.level !== 'model';   // the stream's cross-section at the end of the layer
    const t2 = new THREE.Mesh(new THREE.PlaneGeometry(12, 3), tm); t2.rotation.y = Math.PI / 2; t2.position.set(lay.x0 + P / 2 + SLAB.w / 2 + .06, STREAM.y, 0); t2.renderOrder = 5; world.add(t2); modelOnly.push(t2); t2.visible = st.view.level === 'model';   // model view: on the back of the plate, centred on the stream
    label(new THREE.Vector3(lay.x1 - .25, STREAM.y + 2.6, 0), `L${L} resid · |x| ${norm.toFixed(0)}`, {cls: 'wire', prio: 2, when: lv => lv !== 'model'});
  }
  // an image transformer's residual tiles: a row standing above the model (model view) or above the golden maps (closer views)
  const ROW = {model: {y: SLAB.h + 7, w: 10}, near: {y: STREAM.y + 27, w: 7}};
  const openedTile = () => ({x: bay.s + bay.W / 2, y: STREAM.y + bay.hi + 8.5, w: 4.5});       // an opened block's own tile stays close above its parts
  const rowTop = r => r.y + r.w * .375;                          // tiles are 4 : 3 whatever the stream's width
  /** The words at the left end of the row (and of the maps' row) follow the first block in view. */
  function placeResidNote() {
    const model = st.view.level === 'model', lay = layout[model ? 0 : st.view.first] ?? layout[0];
    if (!lay) return;
    if (st.view.level === 'component' && bay) { const t = openedTile(); residNote?.set(t.x - t.w / 2 - .7, t.y - 1, 0); return; }
    const x = (lay.x0 + lay.x1) / 2;
    residNote?.set(x + (model ? ROW.model.w : ROW.near.w) / 2, rowTop(model ? ROW.model : ROW.near) + (model ? innerWidth < 700 ? 20 : 4 : 2.5), 0);      // a phone has no room beside the row: well above it
    extra?.mapNote?.set(x - 4.5, STREAM.y + 16, 0);
  }
  function ditTile(L, e, note) {
    const vals = unb64(e.b64, e.n), lay = layout[L], x = (lay.x0 + lay.x1) / 2, h = Math.ceil(e.n / 64);
    const tm = new THREE.MeshBasicMaterial({map: imgTexture(vals, 64, h, e.p99), side: THREE.DoubleSide, toneMapped: false});
    const full = `${Ln(L)} · the stream after this block · |x| ${e.norm.toFixed(0)}\n${note}`;
    for (const [view, list] of [['model', modelOnly], ['near', detail]]) {
      const model = view === 'model', own = !model && st.view.level === 'component' && bay?.L === L, r = own ? openedTile() : ROW[view];
      const tile = new THREE.Mesh(new THREE.PlaneGeometry(r.w, r.w * .75), tm), tx = own ? r.x : x;
      tile.position.set(tx, r.y, 0); tile.userData.tip = () => full; world.add(tile); list.push(tile); pick.push(tile); tile.visible = (st.view.level === 'model') === model;
      // every label while there is room; far off, every k-th (model view) or the nearer one (closer views)
      label(new THREE.Vector3(tx, rowTop(r) + .3, 0), `|x| ${e.norm.toFixed(0)}`, {oid: `resid:${L}`, aria: full, cls: 'wire', prio: own ? undefined : 2, ks: own ? undefined : [0],
        when: lv => (lv === 'model') === model && (!model || L % Math.max(1, Math.ceil(52 / Math.max(pxLM, 1))) === 0)});
    }
  }
  /** dit.js asks for the numbers (and builds again when they come). */
  function ditResid() {
    const d = store.sceneExtra?.resid?.(residOn && !residBtn?.disabled);
    if (!d) return;
    for (const l of layers()) { const e = d.layers?.[l.index]; if (e) ditTile(l.index, e, d.note); }
    residNote = new THREE.Vector3(); placeResidNote();
    label(residNote, d.note.replace(' at ', ' at\n'), {cls: 'wire dt-cap', end: true, clamp: true, prio: 1, ks: [0, 1, 2]});
    overTop = Math.max(overTop, rowTop(ROW.near) + 7);
    requestRender();
  }
  store.on('runs', () => { if (residOn && !dit() && `${doneId()}` !== residKey.split('|')[0]) build(); });
  residBtn?.addEventListener('click', () => { residOn = !residOn; localStorage.setItem('wb.ui.resid', residOn ? '1' : '0'); build(); });
  // ---------- controls bar
  ctl.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.lvl) {
      const to = b.dataset.lvl, was = playing, part = to === 'component' ? modOfSel() ?? st.view.focus : st.view.level === 'component' ? st.view.focus : null;
      if (was) holdTrace(to === 'model' ? null : part?.layer ?? (st.view.level === 'layer' ? clampFirst(lookedAt()) + (spanOf() >> 1) : null));
      if (was && to === 'layer' && st.view.level === 'model') setView({level: 'layer', first: Math.round(playL) - (spanOf() >> 1)});   // the layers Trace had reached
      else setLevel(to);
    }
    else if (b.dataset.act === 'reset') reset();
    else if (b.dataset.act === 'back') setLevel('layer');
    else if (b.dataset.act === 'trace') {           // always toggles what you see, and opening it starts the sweep through the layers
      playOpen = !playShown(); syncPlay();
      if (playOpen) { playL = 0; setPlaying(true); }
      requestRender();
    }
    else if (b.dataset.act === 'flow') { animOn = !animOn; b.setAttribute('aria-pressed', String(animOn)); startAnim(); requestRender(); }
  });
  function goLayer(l) {                  // component view: the same part of another layer
    const f = st.view.focus, L = Math.max(0, Math.min(nL() - 1, l)); if (!f || L === f.layer) return;
    store.select(`mod:${L}:${f.mod}`); setView({focus: {...f, layer: L}});
  }
  slider.addEventListener('input', () => { holdTrace(+slider.value + (st.view.level === 'component' ? 0 : spanOf() >> 1)); st.view.level === 'component' ? goLayer(+slider.value) : setView({level: 'layer', first: +slider.value}); });
  function buildsAway(a, b) {
    const away = building().flatMap(jobLayers).filter(L => L < a || L > b);
    return away.length ? ` · building at ${[...new Set(away)].map(L => 'L' + L).join(', ')} (out of view)` : '';
  }
  function updateCtl() {
    const v = st.view, n = nL();
    ctl.querySelectorAll('[data-lvl]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.lvl === v.level)));
    ctl.querySelector('[data-lvl=component]').disabled = !(modOfSel() || v.focus);
    ctl.querySelector('[data-act=back]').hidden = v.level !== 'component';
    const comp = v.level === 'component' && !!v.focus, a = v.level === 'layer' && camTouch > framedAt ? clampFirst(lookedAt()) : clampFirst(v.first);      // the user moved the camera: say what is in view now
    slider.max = Math.max(0, n - (comp ? 1 : spanOf())); slider.value = comp ? v.focus.layer : v.level === 'layer' ? a : v.first; slider.disabled = !comp && v.level !== 'layer';
    slider.title = comp ? 'The same part in another layer' : 'Slide along the layers'; slider.setAttribute('aria-label', comp ? 'Layer of the opened part' : 'First layer in view');
    const b = a + spanOf() - 1;
    const outside = v.level === 'layer' ? Object.keys(edits).map(Number).filter(L => L < a || L > b).length : 0;
    const unit = isFile() ? 'block' : 'layer';
    const said = !n ? '' : v.level === 'model' ? `all ${n} ${unit}s` : v.level === 'component' ? `${Ln(v.focus?.layer)} · ${v.focus?.mod}` :
      `${unit}s ${range(a, b)} of ${n}${outside ? ` · edits on ${outside} other layer(s)` : ''}${buildsAway(a, b)}`;
    if (read.textContent !== said) read.textContent = said;
    const first = labelsEl.querySelector('button[data-oid]'); if (first && !labelsEl.querySelector('button[tabindex="0"]')) first.tabIndex = 0;
  }

  // ---------- live layer glow: while a job runs, the layer the model is computing lights up and a pulse rides the stream.
  // The server records the layer each forward pass enters (/api/activity). Slow passes (big models, long prompts)
  // are shown as the real sampled layer; passes faster than we can poll are drawn as one sweep per forward pass,
  // paced by the measured passes per second (so the sweep speed is real, the exact phase is not).
  // The forward pass is drawn as light travelling down the model: the plates and collars of the layer being computed brighten in their OWN colours
  // (a short fading trail behind), and a hot pulse rides the residual stream at that layer. Nothing is painted over the blocks any more.
  const pulses = [0, 1, 2].map(k => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending, fog: false}));
    m.visible = false; m.renderOrder = 6; m.frustumCulled = false; scene.add(m); return m;
  });
  const lit = new Map();                                   // mesh -> the emissiveIntensity it had before we lit it
  let act = null, actPrev = null, rate = 0, glowTimer = null, glowRaf = null;
  const BOOST = [2.6, 1.1, .45], PULSE_R = [1.15, .75, .5], PULSE_A = [.95, .5, .22];
  function glowOff() {
    for (const [m, v] of lit) if (m.material) m.material.emissiveIntensity = v;
    lit.clear(); pulses.forEach(g => { g.visible = false; });
  }
  // the image pass: s walks the vision blocks (0..V-1), then the projector (V), then the tube into the language model (V+1); the same trail and pulse as a decoder layer
  const visMeshes = idx => idx < visBlocks() ? pick.filter(m => m.visible && (m.userData.oid === `vis:${idx}` || m.userData.oid?.startsWith(`vis:${idx}:`))) : idx === visBlocks() ? pick.filter(m => m.visible && m.userData.oid === 'vproj') : [];
  function visGlow(s, want) {
    const V = visBlocks(); if (!V || !visPts) return;
    const i = Math.floor(s), fr = s - i;
    [0, 1, 2].forEach(k => {
      const idx = i - k; if (idx < 0 || idx > V + 1) return;
      for (const m of visMeshes(idx)) if (m.material?.emissive) want.set(m, Math.max(want.get(m) ?? 0, BOOST[k]));
      const p = idx < V ? new THREE.Vector3(visPts.blocks[idx], visPts.y, visPts.z) : idx === V ? new THREE.Vector3(visPts.projX, visPts.y, visPts.z) : visLink?.getPoint(Math.max(0, Math.min(1, fr)));
      if (!p) return;
      const g = pulses[k]; g.material.color.set(C.accent).lerp(new THREE.Color(0xffffff), .45).multiplyScalar(2.4);
      g.scale.setScalar(PULSE_R[k]); g.position.copy(p); g.material.opacity = PULSE_A[k]; g.visible = true;
    });
  }
  let imgSweep = null;                                    // {t0, dur}: an image pass the poll missed (it is over in milliseconds) is drawn as one sweep through the vision column
  function glowLayer(L, k, want) {
    const lay = layout[L]; if (!lay) return;
    const meshes = st.view.level === 'model' ? [slabs[L]] : pick.filter(m => m.visible && m.userData.oid?.startsWith(`mod:${L}:`));
    for (const m of meshes) if (m?.material?.emissive) want.set(m, Math.max(want.get(m) ?? 0, BOOST[k]));
    const g = pulses[k]; g.material.color.set(C.accent).lerp(new THREE.Color(0xffffff), .45).multiplyScalar(2.4);
    g.scale.setScalar(PULSE_R[k]); g.position.set((lay.x0 + lay.x1) / 2, STREAM.y, 0); g.material.opacity = PULSE_A[k]; g.visible = true;
  }
  function drawGlow() {
    glowRaf = null;
    const n = nL(); if (!n) { glowOff(); requestRender(); return; }
    // age keeps growing between polls (and after polling stops), so a stale reading always ends the glow
    const fresh = !!act && act.age != null && act.age + (performance.now() - act.recv) / 1000 < 1.5, V = visBlocks();
    let vs = null;                                         // where the image pass is (vision block -> projector -> link), null outside it: the language-model layer is never lit during it
    if (V && visPts && fresh && (act.phase === 'vis' || act.phase === 'proj')) { imgSweep = null; vs = act.phase === 'proj' ? V + .5 : (act.vis ?? 0) + .5; }
    else if (V && visPts && imgSweep) { const u = (performance.now() - imgSweep.t0) / imgSweep.dur; if (u >= 1) imgSweep = null; else vs = u * (V + 2); }
    if (vs == null && (!act || act.layer == null || !fresh)) { glowOff(); requestRender(); return; }
    let L;
    if (vs != null) {
      if (imgSweep) { if (glowRaf) cancelAnimationFrame(glowRaf); glowRaf = requestAnimationFrame(drawGlow); }
    } else if (rate * n > 25) {                                    // too fast to sample: sweep once per pass at the measured rate
      const per = Math.max(.35, 1 / rate);                   // never faster than 0.35 s per sweep (readable)
      L = Math.floor(((performance.now() / 1000) % per) / per * n);
      if (glowRaf) cancelAnimationFrame(glowRaf);
      glowRaf = requestAnimationFrame(drawGlow);
    } else L = act.layer;
    const want = new Map(); pulses.forEach(g => { g.visible = false; });
    if (vs != null) visGlow(vs, want); else [0, 1, 2].forEach(k => glowLayer(L - k, k, want));        // a short fading trail behind the current layer
    for (const [m, v] of lit) if (!want.has(m)) { m.material.emissiveIntensity = v; lit.delete(m); }
    for (const [m, b] of want) { if (!lit.has(m)) lit.set(m, m.material.emissiveIntensity); m.material.emissiveIntensity = lit.get(m) + b; }
    requestRender();
  }
  async function pollActivity() {
    try {
      const a = await api('/api/activity'), t = performance.now();
      if (!glowTimer) return;                 // a reply that arrives after the job ended must not restart the glow
      a.recv = t;
      if (actPrev && a.forwards > actPrev.forwards) rate = (a.forwards - actPrev.forwards) / Math.max(.05, (t - actPrev.t) / 1000);
      else if (actPrev && a.forwards === actPrev.forwards) rate *= .5;
      if (a.vforwards != null && actPrev?.vforwards != null && a.vforwards > actPrev.vforwards && a.phase !== 'vis' && a.phase !== 'proj' && visBlocks()) imgSweep = {t0: t, dur: Math.min(2500, 700 + visBlocks() * 45)};
      actPrev = {forwards: a.forwards, vforwards: a.vforwards, t}; act = a;
    } catch { act = null; }
    if (!glowRaf) drawGlow();
  }
  function glowSync() {
    const busy = !hasUnits(st.structure) && (st.jobs || []).some(j => j.status === 'running');
    if (busy && !glowTimer) { actPrev = null; rate = 0; glowTimer = setInterval(pollActivity, 150); pollActivity(); }
    if (!busy && glowTimer) { clearInterval(glowTimer); glowTimer = null; act = null; imgSweep = null; if (glowRaf) cancelAnimationFrame(glowRaf); glowRaf = null; drawGlow(); }
  }
  store.on('jobs', glowSync);
  store.on('jobs', () => { if (traceTimer && !(st.jobs || []).some(j => j.status === 'running')) { traceDelay = 3000; ensureTrace(true); } });

  // ---------- reveal: bring the selected object into view (layer level), widening the span for multi-layer objects
  const visOfIv = id => { for (const [k, e] of Object.entries(visEdits)) if (e.badges.some(b => b.oid === `iv:${id}`)) return k === 'proj' ? 'proj' : +k; return null; };   // vision block K | 'proj' | null
  function layersOfSel(id) {
    const p = parseId(id); if (!p) return [];
    if (p.kind === 'mod' || p.kind === 'resid') return [p.layer];
    if (p.kind === 'iv') return visOfIv(p.id) != null || st.stack.find(i => i.id === p.id)?.part ? [] : [].concat(st.stack.find(i => i.id === p.id)?.layer ?? []);       // an item on a vision weight is not on a language-model layer
    if (p.kind === 'art') { const a = artById(p.id); return a ? (a.type === 'lora' ? a.meta?.layers ?? [] : sourcesOf(a).filter(s => !s.vis).map(s => s.layer)) : []; }
    return [];
  }
  let pickedInScene = false;
  function reveal() {
    if (hasUnits(st.structure)) return;
    const sp = parseId(st.selection), sa = sp?.kind === 'art' ? artById(sp.id) : null;
    if (sa && OVERLAY_TYPES.includes(sa.type) && !store.isShown(sa)) store.overlayAdd('art', sa.id);
    if (sa && SHOWN_TYPES.includes(sa.type) && !st.shown.has(sa.id)) store.toggleShown(sa.id);   // selecting it = see it
    markSelection(); updateCtl();
    const f = st.view.level === 'component' && st.view.focus;      // one part is opened and another one is picked: open that one
    if (f && sp?.kind === 'mod' && layout[sp.layer]) {
      const mod = itemName(sp.layer, sp.path.split('.')[0]);
      if ((mod !== f.mod || sp.layer !== f.layer) && itemsOf(sp.layer).find(m => m.name === mod)?.children?.length) return setView({focus: {layer: sp.layer, mod}});
    }
    if (pickedInScene) return;
    if (sp?.kind === 'vis' && sp.path && sp.vl < visBlocks()) {                                                    // a part of a vision block was picked elsewhere: open that block, and the module it belongs to
      const nm = sp.path.split('.')[0], sub = visCanOpen(nm) ? nm : null;
      if (visOpenK !== sp.vl || (sub && visSub !== nm)) return setVisOpen(sp.vl, sub);
    }
    if ((sp?.kind === 'vis' || sp?.kind === 'vproj') && st.view.level === 'layer' && visBox) return frameBox(visBox);      // vision column: not in the layer view's span, fly there
    const vk = sp?.kind === 'iv' ? visOfIv(sp.id) : sp?.kind === 'art' && sa && sourcesOf(sa).some(x => x.vis) && !sourcesOf(sa).some(x => !x.vis) ? 'art' : null;      // a Stack item / coder on the vision encoder
    if (vk != null && visBlocks()) { if (typeof vk === 'number' && visOpenK !== vk) return setVisOpen(vk); if (visBox) return frameBox(visBox); }
    const ls = layersOfSel(st.selection).filter(L => layout[L]); if (!ls.length || st.view.level === 'model') return;
    const lo = Math.min(...ls), hi = Math.max(...ls), v = st.view;
    if (v.level === 'component' && parseId(st.selection)?.kind === 'mod') return;
    const span = Math.max(defSpan(), Math.min(nL(), hi - lo + 1));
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

  let lastView = '', lastLevel = '';
  function onView() {
    const key = JSON.stringify(st.view);
    if (key === lastView) return; lastView = key;
    const needsBuild = st.view.level === 'component' || childFrame;
    const wasComp = lastLevel === 'component', fromHome = lastLevel === 'model' && st.view.level === 'layer' && camera.position.clone().sub(controls.target).normalize().angleTo(homeDir()) < .05; lastLevel = st.view.level;
    if (needsBuild) build(); else { updateCtl(); applyLevel(); }
    frameView(st.view.level === 'component' && !wasComp && childFrame ? DIRC.clone() : fromHome ? DIR0.clone() : null);
    if (st.view.level === 'component') {                  // its window opens a moment later: fit the block beside it, unless the user has taken the camera
      const windows = () => document.querySelectorAll('.insp').length; let n = windows();
      for (const ms of [200, 600, 1200]) setTimeout(() => { if (st.view.level === 'component' && camTouch <= framedAt && windows() !== n) { n = windows(); frameView(DIRC.clone()); } }, ms);
    }
  }
  new ResizeObserver(() => {
    const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); if (glow) { glow.size(); glow.strength = w < 600 ? .18 : .45; } requestRender();
    keepHome();   // (also while a re-framing is still flying: panels resize in several steps)      // side panels opened / closed
  }).observe(stage);
  let cardOpen = !playEl.hidden;                          // the layer card opened / closed (its text changes height at every step: that alone does not move the camera)
  new ResizeObserver(() => { if (cardOpen !== !playEl.hidden) { cardOpen = !playEl.hidden; keepHome(); if (st.view.level === 'component' && camTouch <= framedAt) frameView(); } }).observe(playEl);
  let framed = false;
  const rebuild = () => { build(); if (!framed && nL()) { framed = true; frameView(homeDir()); } };
  // another model (or the same one reloaded): everything tied to the old one goes - heat map, image texture, opened vision block, cached weight / activation images, the camera's place
  let structSig = null, wasFile = false;
  const sigOf = s => s ? `${s.kind ?? ''}|${s.part ?? ''}|${s.model?.source ?? ''}|${s.layers?.length ?? 0}|${s.vision?.n_layers ?? 0}|${s.vision?.type ?? ''}|${s.vision?.layers_path ?? ''}` : null;
  store.on('structure', s => {
    if (visHeat) { visHeat = null; heatUI(); }
    visRew = null; visFocus = null; clearVisPatch(); imgBox = null;
    visOpenK = null; visSub = null; visBay = null; visBox = null; visPts = null; visLink = null; visShift = []; visImg = {name: null, el: null, loading: null}; imgSweep = null; preS = null;
    for (const k of Object.keys(wCache)) delete wCache[k];
    actData = null; visAct = null;
    const sp = parseId(st.selection);
    if (sp && ((sp.kind === 'vis' || sp.kind === 'vproj') ? !(s?.vision?.n_layers | 0) : sp.layer != null && sp.layer >= (s?.layers?.length | 0))) store.select(null);
    const sig = sigOf(s), fileNow = s?.kind === 'file';
    if (sig !== structSig && (fileNow || wasFile)) { if (['mod', 'resid', 'embed', 'unembed', 'final_norm'].includes(parseId(st.selection)?.kind)) store.select(null); }
    if ((fileNow || isDit(s)) && seeMode === 1) seeMode = 0;           // neuron activity needs a run
    wasFile = fileNow;
    if (sig !== structSig) {                          // a different model: the old camera / view (maybe zoomed into a vision block that is gone) would show an empty grid
      structSig = sig;
      setView({level: 'model', first: 0, span: defSpan(s), focus: null});
      framed = false; playL = 0; playTouched = false;
    }
  });
  ['structure', 'stack', 'shown', 'artifacts', 'activeLoras', 'queue'].forEach(ev => store.on(ev, rebuild));
  let training = '';                       // rebuild when a directly-run training starts or ends
  store.on('jobs', () => { const k = (st.jobs || []).filter(j => j.tool === 'train_moe' && j.status === 'running').map(j => j.id).join(); if (k !== training) { training = k; rebuild(); } });
  let lastImg = st.model?.image || null;                     // a VLM's image was set / changed / cleared: redraw the picture in the vision column
  store.on('model', m => { if (!nL() && !st.structure) build(); const im = m?.image || null; if (im !== lastImg) { lastImg = im; if (visHeat) { visHeat = null; heatUI(); } visRew = null; visFocus = null; clearVisPatch(); if (visBlocks()) build(); } else if (seeMode === 1 && actData) loadVisAct(); });   // same name, new picture: new neuron images
  store.on('view', onView);
  store.on('sceneExtra', () => { rebuild(); keepHome(); });
  store.on('selection', reveal);
  store.on('layout', () => requestRender());
  rebuild();
}
