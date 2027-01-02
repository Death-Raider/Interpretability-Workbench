// The two parts around a text-to-image model (docs/PLAN_2.0.md): the text encoder that reads the prompt and the VAE decoder that makes the
// picture. Each is a closed box that unfolds into one plate per layer. The U view (unet.js) and the transformer view (dit.js + scene.js) own the
// camera and the plates' look: this file only knows what to put where (`host`) and what is drawn on it. Also the inspector of a part.
//
// host = {plate({x,y,z,w,h,d,part,oid,cls,off}) -> mesh, add(object), label(pos, text, {cls, oid, title, under, fixed}) -> node,
//         spot(part) -> {x, y, z, s, dir, grow, rowY (the row's height when it is not the box's)}, rebuild(), frame(points), pose() -> pose, fly(pose), render(), ran(), which(), word()}
import * as THREE from '../vendor/three.module.js';
import {store, parseId, editClass} from './store.js';
import {api} from './api.js';
import {esc} from './ui.js';
import {FILL, EDGE, MAP_RAMP, ramp, paint, bytes, pixelTexture, css} from './unet.js';
import {VAE_COLOR} from './scene.js';

const NAME = {text: 'Text encoder', vae: 'VAE decoder'}, WORD = {text: 'layer', vae: 'unit'}, NOT_YET = 'view and edits: not yet';
export const partLook = part => part === 'text' ? {fill: FILL.emb, edge: EDGE.emb} : {fill: VAE_COLOR, edge: '#6d86e0'};
const phone = matchMedia('(max-width: 760px)');
const MIN_HALF = phone.matches ? 12 : 30;                            // a short row is not blown up to fill the stage

let info = null, infoFor = null, infoJob = null;                       // GET /api/parts of the loaded model
function loadInfo(key, video) {
  if (infoFor !== key) {
    infoFor = key; info = null;
    const none = {layers: [], note: `${NOT_YET} for video models`};
    infoJob = (video ? Promise.resolve({text: none, vae: none}) : api('/api/parts')).then(d => { if (infoFor === key) info = d; }).catch(() => {});
  }
  return infoJob;
}
const count = (name, P) => P.layers?.length ? `${P.layers.length} ${WORD[name]}${P.layers.length === 1 ? '' : 's'}` : NOT_YET;
const itemsOf = (part, i) => (store.state.stack || []).filter(iv => iv.part === part && (i == null || [].concat(iv.layer).includes(i)));
const classOf = es => es.length ? es.every(iv => editClass(iv) === editClass(es[0])) ? editClass(es[0]) : 'mixed' : null;
const colourOf = cls => css(cls === 'mixed' ? '--text-2' : `--${cls}`);
const clean = s => String(s).replace(/<\/w>|^[▁Ġ]/g, '').trim().toLowerCase();

export function createParts({key, video, host}) {
  let open = null, pose = null, openedAt = 0, dead = false, dataKey = '', tok = 0, kept = null, activity = {}, plates = [], heads = [];
  const label = (name, i) => { const l = info[name].layers[i].label; return !phone.matches && l != null && String(l).length <= 8 ? String(l) : `${i}`; };      // a phone: numbers fit

  // ---------- geometry
  function build() {
    plates = []; heads = [];
    if (!info) return;
    for (const name of ['text', 'vae']) {
      const P = info[name]; if (!P) continue;
      const spot = host.spot(name), n = P.layers?.length || 0, look = partLook(name);
      const es = itemsOf(name), cls = classOf(es), off = !!es.length && es.every(iv => !iv.enabled);
      const badge = (list, pos) => {
        if (!list.length) return;
        host.label(pos, list.length > 1 ? `${list.length} edits` : list[0].kind, {cls: `badge cl-${classOf(list)}${list.every(iv => !iv.enabled) ? ' off' : ''}`, oid: `iv:${list[0].id}`, title: list.map(iv => `#${iv.id} ${iv.kind} ${iv.site || ''}`).join('\n')})
          .addEventListener('click', e => { e.stopPropagation(); store.select(`iv:${list[0].id}`); });
      };
      const button = (pos, text, oid, opts) => { const b = host.label(pos, text, {oid, ...opts}); b.addEventListener('click', e => { e.stopPropagation(); click(oid); }); return b; };
      if (open !== name) {
        const s = spot.s;
        const m = host.plate({x: spot.x, y: spot.y, z: spot.z, w: s, h: s, d: s * .45, part: name, oid: `part:${name}`, cls, off});
        m.userData.tip = () => `${NAME[name]} · ${count(name, P)}${P.class ? `\n${P.class}` : ''}${n ? '\nclick to unfold' : ''}`;
        plates.push({mesh: m, name, i: null});
        button(new THREE.Vector3(spot.x, spot.y - s / 2 - .4, spot.z), `${NAME[name]}\n${count(name, P)}${phone.matches && es.length ? `\n${es.length > 1 ? `${es.length} edits` : es[0].kind}` : ''}`, `part:${name}`, {cls: `ext part${phone.matches && cls ? ` cl-${cls}` : ''}`, under: true, fixed: true, title: P.note || NAME[name]});
        if (!phone.matches) badge(es, new THREE.Vector3(spot.x, spot.y + s / 2 + 1.6, spot.z));     // a phone: the box is too small to carry one
        continue;
      }
      // a row of plates (a few rows when there are many), the end nearest the model where the box was
      const cols = phone.matches ? Math.min(6, n) : n <= 18 ? n : Math.ceil(n / 2), rows = Math.ceil(n / cols), s = spot.s * 1.1, pitch = s * (phone.matches ? 1.5 : 1.3), line = s * (phone.matches ? 2.1 : 1.75);
      const x0 = spot.dir < 0 ? spot.x - (cols - 1) * pitch : spot.dir > 0 ? spot.x : spot.x - (cols - 1) * pitch / 2;
      const base = spot.rowY ?? spot.y, top = spot.grow === 'up' ? base + (rows - 1) * line : base;
      for (let i = 0; i < n; i++) {
        const x = x0 + (i % cols) * pitch, y = top - Math.floor(i / cols) * line, oid = `part:${name}:${i}`, mine = itemsOf(name, i), lay = P.layers[i];
        const m = host.plate({x, y, z: spot.z, w: s, h: s, d: .6, part: name, oid, cls: classOf(mine), off: !!mine.length && mine.every(iv => !iv.enabled)});
        const face = new THREE.Mesh(new THREE.PlaneGeometry(s * .9, s * .9), new THREE.MeshBasicMaterial({toneMapped: false, fog: false}));
        face.position.set(x, y, spot.z + .36); face.raycast = () => {}; face.visible = false; host.add(face);
        const plate = {mesh: m, face, name, i, x, y, s};
        m.userData.tip = point => tip(plate, point);
        plates.push(plate);
        button(new THREE.Vector3(x, y - s / 2 - .3, spot.z), label(name, i), oid, {cls: 'child', under: true, fixed: phone.matches, title: `${NAME[name]} · ${lay.label ?? i} · ${lay.type || ''}`});
        badge(mine, new THREE.Vector3(x, y + s / 2 + 1, spot.z));
      }
      const mid = x0 + (cols - 1) * pitch / 2;
      heads = [new THREE.Vector3(mid, top + s / 2 + line * .75, spot.z), new THREE.Vector3(x0 - s, top - (rows - 1) * line - s / 2 - 3, spot.z), new THREE.Vector3(x0 + (cols - 1) * pitch + s, top - (rows - 1) * line - s / 2 - 3, spot.z)];
      button(heads[0], `${NAME[name]} · ${count(name, P)}  ×`, `part:${name}`, {cls: 'ext part head', fixed: true, title: 'Fold it again (Esc)'});
      const note = activity[name]?.note || (!host.ran() ? `generate a picture to see what each ${WORD[name]} does` : '');
      if (note) host.label(new THREE.Vector3(mid, top - (rows - 1) * line - s / 2 - 2.2, spot.z), note, {cls: 'wire part-note', under: true, fixed: true});
    }
    paintFaces();
  }

  // ---------- what is on the plates
  function keptSet() {
    const tokens = activity.text?.tokens || [], word = host.word();
    const out = new Set(kept != null ? [kept] : []);
    if (word) tokens.forEach((t, k) => { if (clean(t) === clean(word)) out.add(k); });
    return out;
  }
  function paintFaces() {
    const mark = keptSet();
    for (const p of plates) {
      if (!p.face) continue;
      let img = null;
      const t = activity.text, u = p.name === 'vae' ? activity.vae?.units?.find(x => x.index === p.i) : null;
      if (p.name === 'text' && t?.layers?.[p.i]) img = bars(t.layers[p.i], t.top ??= topOf(t.layers), mark);
      else if (u) { const v = bytes(u.data); img = paint(u.w, u.h, i => ramp(v[i] / 255, MAP_RAMP)); }
      p.face.material.map?.dispose();
      p.face.visible = !!img;
      if (img) { p.face.material.map = pixelTexture(img); p.face.material.needsUpdate = true; }
    }
    host.render();
  }
  /** The longest bar: the start token is often hundreds of times larger than every word and would flatten them all. */
  function topOf(layers) {
    const all = layers.flat().sort((a, b) => a - b), limit = 10 * all[all.length >> 1];
    return all.findLast(v => v <= limit) ?? all.at(-1);
  }
  function bars(values, hi, mark) {                                     // one bar per prompt token, the first at the top
    const n = values.length, H = Math.max(128, n * 4), c = document.createElement('canvas'); c.width = 128; c.height = H;
    const g = c.getContext('2d'), row = H / n;
    g.fillStyle = '#131312'; g.fillRect(0, 0, 128, H);
    values.forEach((v, k) => {
      if (mark.has(k)) { g.fillStyle = 'rgba(243, 196, 109, .28)'; g.fillRect(0, k * row, 128, row); }
      g.fillStyle = mark.has(k) ? css('--accent') : EDGE.emb; g.fillRect(3, k * row + row * .14, Math.max(2, 122 * Math.min(1, v / (hi || 1))), row * .72);
    });
    return c;
  }
  const tokenAt = (p, point) => { const t = activity.text?.tokens; return p.name === 'text' && t?.length && point ? Math.max(0, Math.min(t.length - 1, Math.floor((p.y + p.s * .45 - point.y) / (p.s * .9) * t.length))) : null; };
  function tip(p, point) {
    const lay = info[p.name].layers[p.i], k = tokenAt(p, point), v = k != null ? activity.text.layers?.[p.i]?.[k] : null;
    const head = `${NAME[p.name]} · ${lay.label ?? p.i}${lay.type ? ` · ${lay.type}` : ''}`;
    if (v != null) return `${head}\n“${activity.text.tokens[k]}” · ${+v.toPrecision(3)} (RMS of what this layer adds)`;
    return `${head}${lay.width ? `\nwidth ${lay.width}` : ''}${lay.h ? ` · ${lay.h}×${lay.w}` : ''}`;
  }

  // ---------- data
  async function load() {
    const name = open, my = ++tok;
    if (!name || !host.ran() || !info?.[name]?.layers?.length) return;
    const which = host.which(), want = `${dataKey}|${which}`;
    if (activity[name]?.key === want) return paintFaces();
    let d;
    try { d = await api(`/api/parts/${name}?which=${which}`); } catch (e) { d = {note: e.message}; }
    if (dead || my !== tok) return;
    const noted = activity[name]?.note !== d.note;
    activity[name] = {...d, key: want};
    noted && d.note ? host.rebuild() : paintFaces();
  }

  // ---------- opening and folding
  function setOpen(name, restore = true) {
    if (name === open) return;
    const was = open;
    open = name; openedAt = performance.now(); kept = null;
    if (name && !was) pose = host.pose();
    host.rebuild();
    if (name) { host.opened?.(); host.frame([...plates.filter(p => p.face).flatMap(p => [-1, 1].flatMap(a => [-1, 1].map(b => new THREE.Vector3(p.x + a * p.s, p.y + b * p.s, p.mesh.position.z)))), ...heads, ...[-1, 1].map(a => new THREE.Vector3(heads[0].x + a * MIN_HALF, heads[0].y, heads[0].z)), heads[0].clone().setY(heads[0].y + (phone.matches ? 12 : 2))]); load(); }
    else if (restore && pose) host.fly(pose);
  }
  function click(oid, point) {
    const q = parseId(oid);
    if (performance.now() - openedAt < 450) return;                     // the second press of a double-click
    if (q.i == null) {
      if (!info[q.part].layers?.length) return;
      return setOpen(open === q.part ? null : q.part);
    }
    const p = plates.find(x => x.mesh.userData.oid === oid);
    if (p) { const k = tokenAt(p, point); if (k != null) { kept = k; paintFaces(); } }
    store.select(oid);
  }

  const offs = [store.on('selection', id => {                           // picked elsewhere (the Stack, the inspector): show it
    const q = parseId(id);
    const name = q?.kind === 'part' && q.i != null ? q.part : q?.kind === 'iv' ? store.state.stack.find(i => i.id === q.id)?.part : null;
    if (name && info?.[name]?.layers?.length) setOpen(name);
  })];
  phone.addEventListener('change', onPhone);
  function onPhone() { if (open) host.rebuild(); }

  loadInfo(key, video).then(() => { if (!dead && info) host.rebuild(); });
  const api_ = {
    build, click, paintFaces,
    get open() { return open; },
    get ready() { return !!info; },
    openable: name => !!info?.[name]?.layers?.length,
    fold: restore => setOpen(null, restore),
    escape() { if (!open) return false; setOpen(null); return true; },
    /** A new run or Stack change: what is on the plates is out of date. */
    refresh(k) { if (k === dataKey) return; const had = !!dataKey; dataKey = k; if (open) { if (!had) host.rebuild(); load(); } },
    reload() { if (open) load(); },
    /** Edge colours for the selection and the pointer (the U view; scene.js does its own). */
    mark(selection, hover) {
      for (const {mesh: m} of plates) {
        const u = m.userData, on = selection === u.oid;
        u.edge.material.color.set(on ? css('--accent') : u.cls ? colourOf(u.cls) : u.base); if (on || u.cls || hover === m) u.edge.material.color.multiplyScalar(1.7);
      }
    },
    anchor: id => plates.find(p => p.mesh.userData.oid === id)?.mesh ?? null,
    legend: () => info && (info.text || info.vae) ? [{title: 'Before and after the model', rows: [
      [EDGE.emb, 'Teal box · Text encoder', 'reads the prompt; click to unfold one plate per layer, with one bar per prompt token (how much the layer adds to it); the kept word is lit in every plate'],
      ['#6d86e0', 'Blue box · VAE decoder', 'makes the picture from the finished latent; click to unfold one plate per unit, showing its map for the finished picture'],
      ['var(--steer)', 'Coloured plate + badge', 'a Stack edit on that layer or unit'],
    ]}] : [],
    destroy() { dead = true; offs.forEach(f => f()); phone.removeEventListener('change', onPhone); },
  };
  return api_;
}

// ---------------------------------------------------------------- inspector (part:<text|vae>[:<layer>])

function actionsFor(part, i) {
  const props = name => store.state.tools[name]?.schema?.properties || {};
  const field = (name, value) => Object.entries(props(name)).find(([, p]) => (p.enum || p.items?.enum || []).includes(value))?.[0];
  const list = [], addPart = field('stack_add', part), byPart = field('stack_bypass', part);
  const at = {layers: String(i), positions: 'all', steps: ''};
  const add = (label_, inputs) => addPart && list.push({tool: 'stack_add', label: label_, inputs: {...at, ...inputs, [addPart]: part}});
  if (part === 'text') {
    add('Stack: scale this layer’s output', {kind: 'scale', site: 'resid_post', factor: 2});
    add('Stack: zero what attention adds', {kind: 'zero', site: 'attn_out'});
    add('Stack: zero what the MLP adds', {kind: 'zero', site: 'mlp_out'});
    add('Stack: add a direction', {kind: 'add', site: 'resid_post', direction: 'random'});
  } else {
    add('Stack: scale this unit’s output', {kind: 'scale', site: 'block_out', factor: 2});
    add('Stack: zero this unit’s output', {kind: 'zero', site: 'block_out'});
  }
  // stack_bypass: which field says what to skip (layer / attn / mlp), and which says the part
  const what = Object.entries(props('stack_bypass')).find(([k, p]) => k !== byPart && (p.enum || []).includes('attn'));
  if (byPart && what) {
    const [k, p] = what;
    for (const [v, text] of part === 'text' ? [[p.enum.includes('layer') ? 'layer' : 'block', 'layer'], ['attn', 'attention'], ['mlp', 'MLP']] : [[p.enum.includes('layer') ? 'layer' : 'block', 'unit']])
      list.push({tool: 'stack_bypass', label: `Stack: skip ${text === 'layer' || text === 'unit' ? `this ${text}` : text}`, inputs: {layers: String(i), [k]: v, [byPart]: part}});
  }
  return list;
}

/** ui = the inspector's helpers: {section, setTitle, kv, actions, weightView} */
export async function buildPart(w, p, ui, live) {
  const m = store.state.model;
  await loadInfo(infoFor ?? `${m?.source}`);
  if (!live()) return;
  const P = info?.[p.part], L = p.i == null ? null : P?.layers?.find(x => x.index === p.i) ?? P?.layers?.[p.i];
  if (!P || (p.i != null && !L)) { ui.setTitle(w, NAME[p.part] || 'Part'); w.body.innerHTML = '<p class="muted">This model has no such part or layer.</p>'; return; }
  ui.setTitle(w, L ? `${NAME[p.part]} · ${WORD[p.part]} ${L.label ?? p.i}${L.type ? ` · ${L.type}` : ''}` : NAME[p.part]);
  const facts = ui.section(w, 'Facts');
  facts.insertAdjacentHTML('beforeend', ui.kv(L ? [['part', esc(p.part)], [WORD[p.part], `${esc(L.label ?? p.i)} (index ${p.i} of ${P.layers.length})`], ['type', L.type ? esc(L.type) : null], ['width', L.width ?? P.width],
    ['picture size', L.h ? `${L.h} × ${L.w}` : null], ['sites', P.sites?.length ? esc(P.sites.join(', ')) : null]]
    : [['part', esc(p.part)], ['name', esc(P.name)], ['class', esc(P.class)], [`${WORD[p.part]}s`, P.layers?.length ?? 0], ['width', P.width]]));
  if (P.note) facts.insertAdjacentHTML('beforeend', `<p class="faint">${esc(P.note)}</p>`);
  if (!L) return;
  // each module has one weight; it opens in the normal weight view (wview.js), a convolution as out × rest
  const sec = ui.section(w, 'Modules'), pane = document.createElement('div');
  for (const mod of L.modules || []) {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'link part-mod'; b.setAttribute('aria-pressed', 'false');
    const dims = mod.shape || [];
    b.innerHTML = `<code>${esc(mod.name)}</code> <span class="faint">[${dims.join(' × ')}]</span>`;
    b.onclick = () => {
      sec.querySelectorAll('.part-mod').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      const name = `part:${p.part}:${p.i}:${mod.name}.weight`;
      pane.replaceChildren(Object.assign(document.createElement('h5'), {textContent: `${mod.name}.weight`}),
        ui.weightView(name, dims.length > 2 ? [dims[0], dims.slice(1).reduce((a, n) => a * n, 1)] : dims, w));
    };
    sec.append(b);
  }
  sec.append(pane);
  const list = actionsFor(p.part, p.i);
  if (list.length) ui.actions(w, list);
}
