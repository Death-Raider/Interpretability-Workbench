// The two parts around a text-to-image model (docs/PLAN_2.0.md): the text encoder that reads the prompt and the VAE decoder that makes the
// picture. Each is a closed box that unfolds into one plate per layer. The U view (unet.js) and the transformer view (dit.js + scene.js) own the
// camera and the plates' look: this file only knows what to put where (`host`) and what is drawn on it. Also the inspector of a part.
//
// host = {plate({x,y,z,w,h,d,part,oid,cls,off, slab?}) -> mesh (slab = {t, sIn, sOut, fill, edge, turn}: one turned plate of an unfolded row),
//         add(object), label(pos, text, {cls, oid, title, under, fixed}) -> node,
//         spot(part) -> {x, y, z, s, dir, grow, rowX, rowY (where the row is when it is not where the box is), from, to (points the row is wired to),
//         extent (more points to frame), short (small labels), stub (length of the 'prompt words' wire), gapY (between rows), rowNames}, rebuild(), frame(points), pose() -> pose, fly(pose), render(), ran(), which(), word()}
import * as THREE from '../vendor/three.module.js';
import {store, parseId, editClass} from './store.js';
import {api} from './api.js';
import {esc} from './ui.js';
import {FILL, EDGE, MAP_RAMP, ramp, paint, bytes, pixelTexture, css, lineOf, diverging, partLabel} from './unet.js';
import {unb64, imgCanvas} from './viewkit.js';
import {vaeSide, unitSlabs} from './imgvae.js';
import {VAE_COLOR} from './scene.js';

const NAME = {text: 'Text encoder', vae: 'VAE decoder'}, WORD = {text: 'layer', vae: 'unit'}, NOT_YET = 'view and edits: not yet';
export const partLook = part => part === 'text' ? {fill: FILL.emb, edge: EDGE.emb} : {fill: VAE_COLOR, edge: '#6d86e0'};
const phone = matchMedia('(max-width: 760px)');
const MIN_HALF = phone.matches ? 12 : 30;                            // a short row is not blown up to fill the stage
// a text encoder layer is drawn as the language model's layers are: a pink attention plate and a green MLP plate (scene.js's colours)
const LAYER = () => [{kind: 'attn', fill: '#43303a', edge: EDGE.attn, t: 1.2, name: 'attention'}, {kind: 'mlp', fill: '#2b3a2d', edge: EDGE.res, t: 2, name: 'MLP'}], FACE = 5.5;
// an unfolded plate is turned about the upright axis, so its broad side (bars, map) and its thickness both show; SIN/COS: where that side's edges are
const TURN = .7, SIN = Math.sin(TURN), COS = Math.cos(TURN);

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
  let open = null, pose = null, openedAt = 0, dead = false, dataKey = '', tok = 0, activity = {}, plates = [], bounds = [], unit = null, unitWide = 0, unitBounds = [];
  const label = (name, i) => { const l = info[name].layers[i].label; return !phone.matches && l != null && String(l).length <= 8 ? String(l) : `${i}`; };      // a phone: numbers fit

  // ---------- geometry
  /** Where the unfolded plates go: a row in running order, or a snake of rows. wide = the room the opened unit needs. */
  function layout(name, spot, wide) {
    const L = info[name].layers, n = L.length, vae = name === 'vae', S = vae ? Math.max(...L.map(l => l.h || 1)) : 1, side = vaeSide(S), small = phone.matches;
    const el = (s, t, more) => ({s, sIn: s, sOut: s, t, half: .42 * s + .28 * t, ...more});
    const items = L.map((l, i) => {
      if (!vae) return {s: FACE, els: [...LAYER().map(k => el(FACE, k.t, {role: k})), ...(small ? [] : [el(6, .1, {role: 'tile'})])]};     // a phone: no residual tiles
      const sOut = side(l.h || S), sIn = l.type === 'up' || l.type === 'down' ? side(L[i - 1]?.h || l.h || S) : sOut, u = unitSlabs(l.type, l.width, sIn, sOut), s = Math.max(sIn, sOut);
      const own = i === unit && wide ? el(s, u.t, {flat: true, half: wide / 2}) : el(s, u.t, {sIn, sOut, slabs: u.slabs});
      return {s, els: i || small ? [own] : [el(6, .1, {role: 'latent'}), own]};
    });
    const inner = vae ? 3.6 : 1.4, gap = vae ? (small ? 2 : 3.6) : (small ? 2.4 : 4);
    const width = it => it.els.reduce((a, e) => a + 2 * e.half + inner, -inner);
    const cols = spot.cols ? Math.min(n, spot.cols(n)) : small ? Math.min(vae ? 4 : 3, n) : vae ? (n <= 24 ? n : Math.ceil(n / 2)) : Math.min(n, n <= 24 ? 6 : 8), rows = Math.ceil(n / cols);
    const groups = Array.from({length: rows}, (_, r) => items.slice(r * cols, (r + 1) * cols)), widths = groups.map(g => g.reduce((a, it) => a + width(it) + gap, -gap)), full = Math.max(...widths);
    const high = groups.map(g => Math.max(...g.map(i => i.s))), ys = [0];       // each row as tall as its own plates
    for (let r = 1; r < rows; r++) ys.push(ys[r - 1] - (high[r - 1] + high[r]) / 2 - (spot.gapY ?? 8));
    const left = spot.dir > 0 ? spot.rowX ?? spot.x : spot.dir < 0 ? spot.x - full : spot.x - full / 2;
    const base = spot.rowY ?? spot.y, top = spot.grow === 'up' ? base - ys.at(-1) : base;
    const at = groups.flatMap((g, r) => {
      const dir = vae && r % 2 ? -1 : 1;                                   // the decoder snakes; the encoder wraps like text, every row left to right
      let cur = dir < 0 ? left + full : left;
      return g.map(it => {
        const from = cur, y = top + ys[r];
        const els = it.els.map((e, j) => { const x = cur + dir * e.half; cur += dir * (2 * e.half + (j + 1 < it.els.length ? inner : gap)); return {...e, x, y, dir, row: r}; });
        return {s: it.s, els, x: (from + cur - dir * gap) / 2, y, dir, row: r};
      });
    });
    return {at, rows, top, bottom: top + ys.at(-1) - high.at(-1) / 2, high: high[0], left, right: left + full};
  }
  /** The point on a plate where a wire touches it: its right (1) or left (-1) edge. */
  const edgeOf = (p, side, z) => {
    if (p.flat) return new THREE.Vector3(p.x + side * p.half, p.y, z);
    const s = (side === p.dir ? p.sOut : p.sIn) / 2;
    return new THREE.Vector3(p.x + side * s * SIN, p.y, z + side * s * COS);
  };
  const wire = pts => host.add(lineOf(pts, '#cfc9bd', .6));
  /** A picture that is not a plate (a residual tile, the latent), turned like the plates. */
  function board(e, z, w, h) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({color: '#232220', toneMapped: false, fog: false, side: THREE.DoubleSide}));
    m.position.set(e.x, e.y, z); m.rotation.y = TURN - Math.PI / 2; m.raycast = () => {}; host.add(m); return m;
  }
  const show = (m, img) => { if (!img) return; m.material.map = pixelTexture(img); m.material.color.set('#ffffff'); m.material.needsUpdate = true; };
  function unfolded(name, spot, P, badge, button) {
    const vae = name === 'vae', z = spot.z, small = phone.matches;
    let opened = null;                                                 // a decoder unit opened into its real parts (the host builds them)
    if (vae && unit != null && host.openUnit) { const l = P.layers[unit]; opened = host.openUnit(unit, l); unitWide = opened.w; }
    const G = layout(name, spot, opened?.w), under = p => p.y - p.s / 2 - .6 - p.s * .07;
    const T = activity.text, els = G.at.flatMap(p => p.els);
    unitBounds = [];
    for (let i = 0; i < G.at.length; i++) {
      const p = G.at[i], lay = P.layers[i], oid = `part:${name}:${i}`, mine = itemsOf(name, i), cls = classOf(mine), off = !!mine.length && mine.every(iv => !iv.enabled);
      const slab = (x, y, zz, sub, o) => host.plate({x, y, z: zz, part: name, oid: sub ? `${oid}:${sub}` : oid, cls, off, slab: {turn: TURN, ...o}});
      let lx = p.x;
      for (const e of p.els) {
        if (e.role === 'latent') {
          const m = board(e, z, 6, 6), L = activity.vae?.latent;
          if (L) { show(m, latentPicture(L)); host.label(new THREE.Vector3(e.x, e.y + 7, z), `latent · ${L.c} × ${L.h} × ${L.w}`, {cls: 'wire', under: true, fixed: true}); }
        } else if (e.role === 'tile') {
          const m = board(e, z, 6, 4), d = T?.layers?.[i];
          if (!d) continue;
          show(m, imgCanvas(unb64(d.b64, d.n), 64, Math.ceil(d.n / 64), d.p99));
          const full = `T${i} resid · |x| ${d.norm.toFixed(0)}`, at = new THREE.Vector3(e.x, e.y - 3, z);
          if (spot.short) button(at, `|x| ${d.norm.toFixed(0)}`, oid, {cls: 'wire', under: true, fixed: true, title: full});
          else host.label(at, full, {cls: 'wire', under: true, fixed: true});
        } else if (e.role) {
          const k = e.role, m = slab(e.x, e.y, z, k.kind, {t: k.t, sIn: FACE, sOut: FACE, fill: k.fill, edge: k.edge});
          m.userData.tip = () => `${NAME.text} · ${lay.label ?? i} · ${k.name}\nclick for its weights`;
          plates.push({mesh: m, meshes: [m], name, i});
        } else if (e.flat) {
          opened.group.position.set(e.x, e.y, z);
          for (const q of opened.items) {
            plates.push({mesh: q.mesh, meshes: [q.mesh], name, i});
            button(new THREE.Vector3(e.x + q.x, e.y + q.y - .5, z), partLabel(q.name), q.mesh.userData.oid, {cls: 'child', under: true, fixed: true, title: q.name});
          }
          for (const q of opened.marks) host.label(new THREE.Vector3(e.x + q.x, e.y + q.y, z), q.text, {cls: 'wire', under: true, fixed: true});
          unitBounds = [-1, 1].flatMap(a => [-9, 14].map(b => new THREE.Vector3(e.x + a * (e.half + 2.5), e.y + b, z)));
          button(new THREE.Vector3(e.x, e.y + 11, z), `${lay.label ?? i}  ×`, oid, {cls: 'ext part head', fixed: true, title: 'Fold it again (Esc)'});
        } else {
          const meshes = e.slabs.map(b => {
            const sIn = e.dir < 0 ? b.sOut : b.sIn, sOut = e.dir < 0 ? b.sIn : b.sOut, dx = b.dx * e.dir;
            const m = slab(e.x + dx * COS, e.y, z - dx * SIN, '', {t: b.t, sIn, sOut, fill: FILL[b.kind], edge: EDGE[b.kind]});
            m.userData.dx = dx; m.userData.front = {t: b.t, s: sIn};
            return m;
          });
          const first = meshes.reduce((a, m) => m.userData.dx < a.userData.dx ? m : a), f = first.userData.front;
          const face = new THREE.Mesh(new THREE.PlaneGeometry(f.s * .92, f.s * .92), new THREE.MeshBasicMaterial({toneMapped: false, fog: false}));
          face.rotation.y = -Math.PI / 2; face.position.x = -f.t / 2 - .04; face.raycast = () => {}; face.visible = false; first.add(face);
          const entry = {mesh: meshes[0], meshes, face, name, i};
          for (const m of meshes) m.userData.tip = () => tip(entry);
          plates.push(entry); lx = e.x;
        }
      }
      if (!vae) lx = (p.els[0].x + p.els[1].x) / 2;
      const opened_ = p.els.some(e => e.flat);
      // the encoder's layer names go above (the residual tiles' labels are below); the decoder's alternate in height
      const ly = vae ? under(p) - (!small && i % 2 ? 7.5 : 0) : p.y + p.s / 2 + (small ? -p.s - .6 : spot.short ? 5 : 3.6);
      const named = !spot.rowNames || !i || G.at[i - 1].els[0].row !== p.els[0].row;     // no room for all: each row's first
      if (!opened_ && named) button(new THREE.Vector3(lx, ly, z), label(name, i), oid, {cls: 'child', under: true, fixed: small, title: `${NAME[name]} · ${lay.label ?? i} · ${lay.type || ''}`});
      badge(mine, new THREE.Vector3(lx, p.y + p.s / 2 + (vae ? 1.6 : 6), z));
    }
    for (let j = 1; j < els.length; j++) {
      const a = els[j - 1], p = els[j];
      if (a.row === p.row) wire([edgeOf(a, p.dir, z), edgeOf(p, -p.dir, z)]);
      else if (!vae) {                                                 // wrapped: out to the right, back between the rows, in from the left
        const out = G.right + 2, back = G.left - 2, y = (a.y + p.y) / 2 - .5;
        wire([edgeOf(a, 1, z), new THREE.Vector3(out, a.y, z), new THREE.Vector3(out, y, z), new THREE.Vector3(back, y, z), new THREE.Vector3(back, p.y, z), edgeOf(p, -1, z)]);
      } else {                                                           // the snake turns: out of the side, down, and back in
        const out = a.dir > 0 ? Math.max(a.x + a.half, p.x + p.half) + 1.5 : Math.min(a.x - a.half, p.x - p.half) - 1.5;
        wire([edgeOf(a, a.dir, z), new THREE.Vector3(out, a.y, z), new THREE.Vector3(out, p.y, z), edgeOf(p, -p.dir, z)]);
      }
    }
    const first = els[0], last = els.at(-1), extent = [...spot.extent || []];
    if (vae) { if (spot.from) wire([spot.from, edgeOf(first, -first.dir, z)]); }
    else {                                                             // what goes in: the words
      const a = edgeOf(first, -first.dir, z), b = new THREE.Vector3(a.x - first.dir * (spot.stub ?? (small ? 10 : 7)), first.y, z);
      wire([b, a]); extent.push(b.clone().setX(b.x - first.dir * 5));
      host.label(new THREE.Vector3(b.x, b.y - .6, z), 'prompt words', {cls: 'wire', under: true, fixed: true});
    }
    if (spot.to) {
      const a = edgeOf(last, last.dir, z);
      wire(vae ? [a, spot.to] : [a, new THREE.Vector3(Math.max(spot.to.x, a.x + 2), a.y, z), spot.to]);
    }
    const mid = (G.left + G.right) / 2, bottom = G.bottom;
    if (!vae && !small && !spot.short) extent.push(new THREE.Vector3(mid, bottom - 24, z), new THREE.Vector3(G.right + 9, G.top, z));       // room below for the floating pictures card
    const head = new THREE.Vector3(mid, G.top + G.high / 2 + (small ? 13 : !vae && spot.short ? 12 : 6.5), z);
    const at = !vae && T?.layers ? ` · at “${T.tokens[T.word].trim() || '␣'}”` : '';
    button(head, `${NAME[name]} · ${count(name, P)}${at}  ×`, `part:${name}`, {cls: 'ext part head', fixed: true, title: 'Fold it again (Esc)'});
    const note = activity[name]?.note || (!host.ran() ? `generate a picture to see what each ${WORD[name]} does` : '');
    if (note) host.label(new THREE.Vector3(mid, bottom - 3.5, z), note, {cls: 'wire part-note', under: true, fixed: true});
    bounds = [...els.flatMap(p => [-1, 1].flatMap(a => [-1, 1].map(b => new THREE.Vector3(p.x + a * p.half, p.y + b * p.s / 2, z + (p.flat ? 0 : a * p.s * COS / 2))))),
      head, ...[-1, 1].map(a => new THREE.Vector3(mid + a * MIN_HALF, head.y, z)), head.clone().setY(head.y + 2), ...extent];
  }
  function build() {
    plates = [];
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
        button(spot.labelAt ?? new THREE.Vector3(spot.x, spot.y - s / 2 - .4, spot.z), `${NAME[name]}\n${count(name, P)}${phone.matches && es.length ? `\n${es.length > 1 ? `${es.length} edits` : es[0].kind}` : ''}`, `part:${name}`, {cls: `ext part${phone.matches && cls ? ` cl-${cls}` : ''}`, under: true, fixed: true, title: P.note || NAME[name]});
        if (!phone.matches) badge(es, new THREE.Vector3(spot.x, spot.y + s / 2 + 1.6, spot.z));     // a phone: the box is too small to carry one
        continue;
      }
      unfolded(name, spot, P, badge, button);
    }
    paintFaces();
  }

  // ---------- what is on the plates
  function paintFaces() {
    for (const p of plates) {
      if (!p.face) continue;
      const u = activity.vae?.units?.find(x => x.index === p.i);
      p.face.material.map?.dispose();
      p.face.visible = !!u;
      if (!u) continue;
      const v = bytes(u.data);
      p.face.material.map = pixelTexture(paint(u.w, u.h, i => ramp(v[i] / 255, MAP_RAMP))); p.face.material.needsUpdate = true;
    }
    if (open === 'text' && activity.text && activity.text.asked !== (host.word() || '')) load();      // another word picked
    host.render();
  }
  /** The latent's first channels as tiles, signed. */
  function latentPicture(L) {
    const v = new Int8Array(bytes(L.data).buffer), cols = Math.ceil(Math.sqrt(L.n)), c = document.createElement('canvas');
    c.width = cols * (L.w + 2); c.height = Math.ceil(L.n / cols) * (L.h + 2);
    const g = c.getContext('2d'); g.fillStyle = '#6a5420'; g.fillRect(0, 0, c.width, c.height);
    for (let k = 0; k < L.n; k++) g.drawImage(paint(L.w, L.h, i => diverging(v[k * L.w * L.h + i], 127)), (k % cols) * (L.w + 2) + 1, Math.floor(k / cols) * (L.h + 2) + 1);
    return c;
  }
  function tip(p) {
    const lay = info[p.name].layers[p.i];
    return `${NAME[p.name]} · ${lay.label ?? p.i}${lay.type ? ` · ${lay.type}` : ''}${lay.width ? `\nwidth ${lay.width}` : ''}${lay.h ? ` · ${lay.h}×${lay.w}` : ''}`;
  }

  // ---------- data
  /** The token number of the picked word (a word may be several tokens: its last one); -1 = none, the server takes the last one. */
  function tokenOf(tokens, word) {
    const want = clean(word);
    for (let j = tokens.length - 1; want && j >= 0; j--) for (let i = j, got = ''; i >= 0 && got.length < want.length; i--) { got = clean(tokens[i]) + got; if (got === want) return j; }
    return -1;
  }
  async function load() {
    const name = open, my = ++tok;
    if (!name || !host.ran() || !info?.[name]?.layers?.length) return;
    const which = host.which(), word = name === 'text' ? host.word() || '' : '', want = `${dataKey}|${which}|${word}`;
    if (activity[name]?.key === want) return paintFaces();
    let d;
    try {
      if (name === 'vae') d = await api(`/api/parts/vae?which=${which}`);
      else {
        d = await api(`/api/parts/text/resid?which=${which}`);
        const k = tokenOf(d.tokens, word);
        if (k >= 0 && k !== d.word) d = await api(`/api/parts/text/resid?which=${which}&word=${k}`);
      }
    } catch (e) { d = name === 'vae' ? {note: e.message} : {}; }          // an older server has no residual route: the tiles stay empty
    if (dead || my !== tok) return;
    activity[name] = {...d, key: want, asked: word};
    host.rebuild();
  }

  // ---------- opening and folding
  function setOpen(name, restore = true) {
    if (name === open) return;
    const was = open;
    open = name; openedAt = performance.now(); unit = null;
    if (name && !was) pose = host.pose();
    host.rebuild();
    if (name) { host.opened?.(); host.frame(bounds); load(); }
    else if (restore && pose) host.fly(pose);
  }
  /** A decoder unit into its real parts (where the host can), or back. */
  function setUnit(i) {
    if (!host.openUnit || i === unit) return;
    unit = i; openedAt = performance.now(); host.rebuild();
    setTimeout(() => { if (!dead && open && unit === i) host.frame(i == null ? bounds : unitBounds); }, 120);      // after the inspector window is there
  }
  function click(oid) {
    const q = parseId(oid);
    if (performance.now() - openedAt < 450) return;                     // the second press of a double-click
    if (q.i == null) {
      if (!info[q.part].layers?.length) return;
      return setOpen(open === q.part ? null : q.part);
    }
    store.select(oid);
    if (q.part === 'vae' && !q.mod) setUnit(q.i === unit ? null : q.i);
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
    escape() { if (!open) return false; if (unit != null) setUnit(null); else setOpen(null); return true; },
    /** A new run or Stack change: what is on the plates is out of date. */
    refresh(k) { if (k === dataKey) return; const had = !!dataKey; dataKey = k; if (open) { if (!had) host.rebuild(); load(); } },
    reload() { if (open) load(); },
    /** Edge colours for the selection and the pointer (the U view; scene.js does its own). */
    mark(selection, hover) {
      for (const m of plates.flatMap(p => p.meshes ?? [p.mesh])) {
        const u = m.userData, on = selection === u.oid;
        u.edge.material.color.set(on ? css('--accent') : u.cls ? colourOf(u.cls) : u.base); if (on || u.cls || hover === m) u.edge.material.color.multiplyScalar(1.7);
      }
    },
    /** The last plate of an unfolded row, and whether the row is a snake: what follows it goes to the right, or below when the row runs leftward. */
    exit(name, spot) { const p = layout(name, spot, unit != null ? unitWide : 0).at.at(-1).els.at(-1); return {x: p.x, y: p.y, s: p.s, half: p.half, below: p.dir < 0}; },
    anchor: id => plates.find(p => p.mesh.userData.oid === id || p.mesh.userData.oid.startsWith(`${id}:`))?.mesh ?? null,
    legend: () => info && (info.text || info.vae) ? [{title: 'Before and after the model', rows: [
      [EDGE.emb, 'Teal box · Text encoder', 'reads the prompt; click to unfold its layers, drawn like a language model’s: pink attention plate, green MLP plate, then a tile of the residual stream at one word (pick a word to change it)'],
      ['#6d86e0', 'Blue box · VAE decoder', 'the steps run on a small latent, this makes the real picture from it after the last step; click to unfold one plate per unit (green resnet, pink attention, sand upsampler; face = resolution, thickness = channels), showing its map for the finished picture'],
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

/** A small bar list: what one text encoder layer adds to each word. */
async function changes(sec, i, live) {
  sec.insertAdjacentHTML('beforeend', '<p class="faint">There is no logit lens here: a text encoder has no output words.</p>');
  let d;
  try { d = await api('/api/parts/text?which=x'); } catch (e) { d = {note: e.message}; }
  if (!live() || !d.layers?.[i]) return sec.insertAdjacentHTML('beforeend', `<p class="muted">${esc(d.note || 'Generate a picture to see it.')}</p>`);
  // the longest bar: the start token is often hundreds of times larger than every word and would flatten them all
  const all = d.layers.flat().sort((a, b) => a - b), top = all.findLast(v => v <= 10 * all[all.length >> 1]) || all.at(-1) || 1;
  sec.insertAdjacentHTML('beforeend', `<div style="display:grid;grid-template-columns:auto 1fr auto;gap:2px 8px;align-items:center;font:12px var(--mono)">${d.layers[i].map((v, k) =>
    `<span>${esc(d.tokens[k])}</span><span style="height:8px;width:${Math.min(100, 100 * v / top)}%;min-width:2px;background:${EDGE.emb}"></span><span class="faint">${+v.toPrecision(3)}</span>`).join('')}</div>`);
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
  if (p.part === 'text') changes(ui.section(w, 'How much this layer changes each word'), p.i, live);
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
    if (p.mod && !pane.childElementCount && (p.mod === 'attn' ? /(^|_)attn\.(q_proj|to_q)/ : p.mod === 'mlp' ? /^mlp\./ : null)?.test(mod.name)) b.click();
    else if (p.mod === mod.name) b.click();
  }
  sec.append(pane);
  const list = actionsFor(p.part, p.i);
  if (list.length) ui.actions(w, list);
}
