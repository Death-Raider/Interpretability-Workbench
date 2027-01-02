// A text-to-image or text-to-video transformer (docs/PLAN_1.4.md, 1.5). Its blocks are drawn by scene.js like a text model's layers; this file adds what is around
// them: the bottom bar, the prompt's words, the picture at the current step, the picture the model is heading for and each block's map.
// Everything here is made when such a model is loaded and removed when it is not.
import * as THREE from '../vendor/three.module.js';
import {store, isDit} from './store.js';
import {api, runTool, cancelJob} from './api.js';
import {esc, toast} from './ui.js';
import {createParts, partLook} from './parts.js';
import {buildParts, lineOf} from './unet.js';

const SIZES = [256, 320, 384, 448, 512], PX = 512;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const GOLD = [[27, 26, 25], [106, 74, 36], [243, 196, 109], [255, 236, 196]];
const DEFAULTS = {prompt: 'a red apple on a wooden table', negative: '', size: 256, steps: 12, guidance: 4, seed: 0};
const phone = matchMedia('(max-width: 760px)');

const gold = t => {
  const x = Math.max(0, Math.min(1, t)) * (GOLD.length - 1), i = Math.min(GOLD.length - 2, x | 0), f = x - i;
  return GOLD[i].map((v, k) => v + (GOLD[i + 1][k] - v) * f);
};
export const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
const canvas = (w, h) => Object.assign(document.createElement('canvas'), {width: w, height: h});
/** A map of w × h values (8-bit) as a golden picture. */
export function heat(w, h, v, alpha = () => 255) {
  const c = canvas(w, h), g = c.getContext('2d'), im = g.createImageData(w, h);
  for (let i = 0; i < w * h; i++) im.data.set([...gold(v[i] / 255), alpha(v[i] / 255)], i * 4);
  g.putImageData(im, 0, 0); return c;
}

/** Where two pictures of one size differ, 4 times stronger. */
export function difference(a, b) {
  const c = canvas(a.naturalWidth, a.naturalHeight), g = c.getContext('2d', {willReadFrequently: true});
  g.drawImage(a, 0, 0); const x = g.getImageData(0, 0, c.width, c.height);
  g.drawImage(b, 0, 0, c.width, c.height); const y = g.getImageData(0, 0, c.width, c.height);
  for (let i = 0; i < x.data.length; i += 4) for (let k = 0; k < 3; k++) x.data[i + k] = Math.min(255, 4 * Math.abs(x.data[i + k] - y.data[i + k]));
  g.putImageData(x, 0, 0); return c;
}

/** A chat template's marker, role or white space: not a word of the user's. */
const templated = (tokens, i) => { const t = String(tokens[i]).trim(); return !t || /^<\|.*\|>$|^<\/?(think|s|bos|eos|pad)>$/.test(t) || (/^(system|user|assistant)$/.test(t) && /im_start/.test(tokens[i - 1] || '')); };

/** The prompt's words as buttons in `el`: hover shows one, a click keeps it. -> {set(tokens, title), shown (index or null)}; changed() after each change. */
export function wordList(el, changed) {
  let kept = null, hovered = null, key = '';
  const hover = i => { if (i === hovered) return; hovered = i; changed(); };
  const wordOf = e => { const b = e.target.closest('[data-i]'); return b ? +b.dataset.i : null; };
  el.addEventListener('pointerover', e => { if (e.pointerType !== 'touch') hover(wordOf(e)); });
  el.addEventListener('pointerleave', () => hover(null));
  el.addEventListener('focusin', e => { if (e.target.matches(':focus-visible')) hover(wordOf(e)); });
  el.addEventListener('focusout', () => hover(null));
  el.addEventListener('click', e => {
    const i = wordOf(e); if (i == null) return;
    kept = kept === i ? null : i; hovered = null;
    el.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.i === kept)));
    changed();
  });
  el.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey) return;
    e.stopPropagation();                                             // the scene's arrows and WASD are not for this list
    const d = /Down|Right/.test(e.key) ? 1 : /Up|Left/.test(e.key) ? -1 : 0, all = [...el.children];
    if (d) { e.preventDefault(); all[Math.max(0, Math.min(all.length - 1, all.indexOf(document.activeElement) + d))]?.focus(); }
  });
  return {
    get shown() { return hovered ?? kept; },
    get kept() { return kept; },
    set(tokens, title) {
      const next = JSON.stringify(tokens);
      el.hidden = !tokens.length;
      if (next === key) return;
      key = next; kept = hovered = null;
      el.innerHTML = tokens.map((t, i) => `<button type="button" data-i="${i}" aria-pressed="false" title="Word ${i}: hover to see ${title}, click to keep it">${esc(String(t).trim() || '␣')}</button>`).join('');
    },
  };
}

export function initDit(el) {
  let view = null, sig = '';
  const resid = document.getElementById('btn-resid');
  let residWas = null, residTitle = '';
  store.on('structure', s => {
    const next = isDit(s) ? `${s.model?.source}|${s.layers.length}` : '';
    if (next && resid && !residWas) residWas = {title: resid.title};
    if (next && resid) {
      resid.disabled = !!s.model?.video;
      resid.title = residTitle = s.model?.video ? 'Not for video models yet: one step holds too many tokens to read again for this'
        : 'Residual stream after every block at one square of the picture (click one) or one picked prompt word';
    } else if (residWas) {
      if (resid.title === residTitle) { resid.disabled = false; resid.title = residWas.title; }      // not if a UNet or VAE view has just taken the button
      residWas = null;
    }
    const trace = el.querySelector('[data-act=trace]'); if (trace) trace.hidden = !!next;
    if (next === sig) return;
    sig = next; view?.destroy(); view = next ? createView(el) : null;
  });
}

function createView(el) {
  const st = store.state, offs = [], abort = new AbortController(), on = (ev, fn) => offs.push(store.on(ev, fn));
  let dead = false, run = null, version = 0, stateTok = 0, picTok = 0, step = 0, which = 'x', playTimer = 0, goTimer = 0, job = null, busy = false;
  let list = null, scene3d = null, deep = false, positions = null, mapData = null, wordData = null;
  const images = new Map(), answers = new Map();
  const own = st.structure?.model || {};                               // the model's own default steps, guidance and frames
  const video = !!own.video, tool = video ? 'text_to_video' : 'text_to_image';
  const latentOf = i => own.latent_of?.[i] ?? 0;                        // the latent frame that holds frame i: every video family has its own rule
  let t = 0, clipOn = false, clipTimer = 0, clipSet = null, clipKey = '', mapsBusy = false, mapsAgain = false;     // video: the frame shown and its loop
  const lastT = () => (run?.frames ?? 1) - 1;
  const nSteps = () => run?.steps ?? 0, done = () => step >= nSteps(), mapStep = () => Math.max(0, Math.min(step, nSteps() - 1));
  const edited = () => !!(Array.isArray(run?.edits) ? run.edits.length : run?.edits);
  let wasGone = false;                  // the Stack no longer holds the edits this run was compared with
  const gone = () => {
    if (!edited() || !Array.isArray(run.edits)) return false;
    const on = st.stack.filter(i => i.enabled), ids = a => a.filter(i => i.part !== 'vae').map(i => i.id).sort().join();
    return !run.edits.some(e => on.some(i => i.id === e.id)) || ids(run.edits) !== ids(on);
  };

  // the two pictures, drawn once on canvases: the 3D billboards and the phone card both show them
  const now = canvas(PX, PX), ahead = canvas(PX, PX);
  let nowImg = null, aheadImg = null;

  const schema = st.tools[tool]?.schema?.properties || {};
  const first = k => (['steps', 'guidance', 'frames'].includes(k) ? own[k] : null) ?? schema[k]?.default ?? DEFAULTS[k];
  const range = (k, lo, hi, by) => { const a = schema[k]?.minimum ?? lo, b = schema[k]?.maximum ?? hi; return Array.from({length: Math.floor((b - a) / by) + 1}, (_, i) => a + i * by); };
  const sizes = video ? range('size', 256, 512, 32) : SIZES, frameCounts = own.frame_counts || [];
  const options = list => list.map(s => `<option>${s}</option>`).join('');

  // ---------- the bar, the phone card, the words
  const root = document.createElement('div');
  root.className = video ? 'dt-dock dt-video' : 'dt-dock';
  const field = (k, label, attrs, cls = '') => `<label class="dt-f ${cls}"><span>${label}</span><input name="${k}" ${attrs}></label>`;
  root.innerHTML = `
    <div class="dt-card" hidden>
      <figure><canvas class="dt-now" width="${PX}" height="${PX}" role="img"></canvas><figcaption></figcaption></figure>
      <figure><canvas class="dt-ahead" width="${PX}" height="${PX}" role="img" aria-label="The picture the model is heading for"></canvas><figcaption>heading for</figcaption></figure>
    </div>
    <form class="dt-bar" aria-label="${video ? 'Text to video' : 'Text to image'}" novalidate>
      <div class="dt-row">
        ${field('prompt', 'prompt', 'type="text" autocomplete="off"', 'dt-prompt')}
        ${video ? '' : field('negative', 'negative prompt', 'type="text" autocomplete="off" placeholder="nothing"', 'dt-neg dt-opt')}
      </div>
      <div class="dt-row">
        <label class="dt-f dt-opt"><span>size</span><select name="size">${options(sizes)}</select></label>
        ${video ? `<label class="dt-f dt-opt"><span>frames</span><select name="frames">${options(frameCounts)}</select></label>` : ''}
        ${field('steps', 'steps', 'type="number" min="1" max="100" step="1"', 'dt-num dt-opt')}
        ${video ? '' : field('guidance', 'guidance', 'type="number" min="0" step="0.5"', 'dt-num dt-opt')}
        ${field('seed', 'seed', 'type="number" step="1"', 'dt-num dt-opt')}
        <button type="button" class="dt-more" aria-expanded="false">Settings</button>
        <button type="submit" class="primary dt-go">Generate</button>
        ${video ? '<button type="button" class="dt-save" hidden title="Download the finished video as an animated WebP (the plain one while “plain” is shown)">save clip</button>' : ''}
        <span class="dt-est faint"></span>
        <span class="dt-job" hidden role="status"><span class="dt-track"><i></i></span><span class="dt-jobtext"></span><button type="button" class="dt-cancel">Cancel</button></span>
      </div>
      <div class="dt-row dt-steps" hidden>
        ${video ? '<span class="dt-lab" aria-hidden="true">step</span>' : ''}
        <button type="button" class="icon" data-b="play" aria-label="Play the steps" title="Play / pause">▶</button>
        <button type="button" class="icon" data-b="prev" aria-label="Previous step" title="Previous step">‹</button>
        <button type="button" class="icon" data-b="next" aria-label="Next step" title="Next step">›</button>
        <input type="range" class="dt-slider" min="0" max="0" aria-label="Step">
        <span class="dt-read num" aria-live="polite"></span>
        <span class="ov-seg dt-which" role="group" aria-label="Finished picture" hidden><button type="button" data-w="x">with edits</button><button type="button" data-w="plain">plain</button><button type="button" data-w="diff" title="Where the two differ, 4 times stronger">difference</button></span>
        <span class="dt-gone faint" hidden>The edit this was compared with is gone: plain picture.</span>
      </div>
      ${video ? `<div class="dt-row dt-frames" hidden>
        <span class="dt-lab" aria-hidden="true">frame</span>
        <button type="button" class="icon" data-c="play" aria-label="Play the video" title="Play / pause the video">▶</button>
        <button type="button" class="icon" data-c="prev" aria-label="Previous frame" title="Previous frame">‹</button>
        <button type="button" class="icon" data-c="next" aria-label="Next frame" title="Next frame">›</button>
        <input type="range" class="dt-slider dt-fslider" min="1" max="1" aria-label="Frame">
        <span class="dt-read dt-fread num"></span>
      </div>` : ''}
    </form>`;
  const words = document.createElement('div');
  words.className = 'dt-words dit scroll'; words.hidden = true; words.setAttribute('role', 'group'); words.setAttribute('aria-label', 'Words of the prompt: where the picture looks at each');
  words.innerHTML = `<div class="dt-wh"><span>Your prompt: hover a word to see where the ${video ? 'video' : 'picture'} looks at it</span><button type="button" class="dt-all" aria-pressed="false" title="Also show the chat template's own tokens">show all</button></div><div class="dt-wl"></div>`;
  const wordBox = words.querySelector('.dt-wl'), all = words.querySelector('.dt-all');
  all.addEventListener('click', () => { all.setAttribute('aria-pressed', String(words.classList.toggle('all'))); scene3d?.requestRender(); });
  el.append(root, words); el.classList.add('dit-on');
  const form = root.querySelector('form'), card = root.querySelector('.dt-card'), go = root.querySelector('.dt-go'), est = root.querySelector('.dt-est');
  const jobEl = root.querySelector('.dt-job'), stepsRow = root.querySelector('.dt-steps'), slider = root.querySelector('.dt-slider'), read = root.querySelector('.dt-read'), seg = root.querySelector('.dt-which'), goneNote = root.querySelector('.dt-gone');
  const more = root.querySelector('.dt-more'), framesRow = root.querySelector('.dt-frames'), fslider = root.querySelector('.dt-fslider'), fread = root.querySelector('.dt-fread'), save = root.querySelector('.dt-save');
  save?.addEventListener('click', () => saveClip());
  const keys = [...Object.keys(DEFAULTS), 'frames'].filter(k => form.elements[k]);
  for (const k of keys) form.elements[k].value = first(k);
  const dockSize = new ResizeObserver(() => el.style.setProperty('--dt-h', `${root.offsetHeight}px`));     // the 3D stage ends above the dock
  dockSize.observe(root);

  // the words stand beside the front picture in the model view; on a phone, and in the closer views where that picture is not drawn, they and
  // the two pictures are a card above the bar
  const inCard = () => phone.matches || deep || !!parts?.open;
  function placeWords() {
    card.hidden = !inCard() || !run;
    card.classList.toggle('words', !!parts?.open);                          // a part takes the stage: only the words
    card.classList.toggle('float', !phone.matches);
    if (inCard()) { if (words.parentNode !== card) card.append(words); words.style.cssText = ''; } else if (words.parentNode !== el) el.append(words);
    scene3d?.requestRender();
  }
  phone.addEventListener('change', () => { placeWords(); store.emit('sceneExtra'); }, {signal: abort.signal});

  // ---------- the text encoder and the VAE decoder (js/parts.js): built inside scene.js's build, beside the ends of the model
  let sc = null, plates = [];                                          // what the last build gave: scene.js's helpers and where things are
  const BOX = 18;                                                      // a folded part: about a block plate
  /** Room between each end of the model and its picture: the part's folded box stands there. */
  const gapOf = xEnd => Math.max(60, xEnd * .2);
  function slabBox(x, y, z, t, s, colour, oid) {
    const m = sc.box(x, y - s / 2, z, t, s, s, new THREE.Color(colour).multiplyScalar(.3), {oid, glass: true, tint: new THREE.Color(colour)});
    m.userData.fill = colour;
    return m;
  }
  /** Where a part is: folded, a box on the line beside an end of the model; unfolded, a row along that line. */
  function spotOf(name) {
    const y = sc.STREAM.y, G = gapOf(sc.xEnd), text = name === 'text', x = text ? -6 - G / 2 : sc.xEnd + 7 + G / 2;
    // its name goes below and to the right: the model climbs to the right on screen, so that side of a box is empty
    if (parts.open !== name) return {x, y, z: 0, s: BOX, labelAt: new THREE.Vector3(x + (text ? 7 : 13), y - BOX / 2 - 3, 0)};
    const base = {y, z: 0, s: BOX, rowY: y, grow: 'up', short: true, gapY: phone.matches ? 18 : 13, rowNames: phone.matches};
    if (text) return {...base, x: -10, dir: -1, stub: 18, cols: n => phone.matches ? 6 : Math.ceil(Math.sqrt(n * 2.3)), to: new THREE.Vector3(-5.8, y, 0)};
    const spot = {...base, x: sc.xEnd + 21, dir: 1, from: new THREE.Vector3(sc.xEnd + 6.3, y, 0), ...(phone.matches && {cols: () => 5})};
    if (!phone.matches) {                                              // the finished picture ends the row
      const e = parts.exit('vae', spot), at = new THREE.Vector3(e.x + e.half + 7 + PICTURE / 2, e.y, 0);
      spot.end = at; spot.to = at.clone().setX(at.x - PICTURE / 2);
      spot.extent = [spot.from, ...[-1, 1].map(b => new THREE.Vector3(at.x + PICTURE / 2, at.y + b * PICTURE / 2, 0))];
    }
    return spot;
  }
  const PICTURE = 22;                                                  // the picture's size at the end of the decoder's row
  const parts = createParts({key: st.structure.model?.source, video, host: {
    plate({x, y, z, w, h, d, part, oid, cls, off, slab}) {
      if (slab) { w = slab.t; h = d = Math.max(slab.sIn, slab.sOut); }
      const look = partLook(part), colour = cls && !off ? css(cls === 'mixed' ? '--text-2' : `--${cls}`) : slab?.edge ?? look.edge;
      const m = sc.box(x, y - h / 2, z, w, h, d, new THREE.Color(colour).multiplyScalar(cls && !off ? .5 : .3), {oid, glass: true, tint: new THREE.Color(colour)});
      if (cls) { m.userData.hl = new THREE.Color(css(cls === 'mixed' ? '--text-2' : `--${cls}`)).multiplyScalar(1.6); m.userData.edges.material.color.copy(m.userData.hl); }
      if (slab) m.rotation.y = slab.turn;
      m.userData.partClick = point => parts.click(oid, point);
      plates.push(m); return m;
    },
    openUnit(i, l) {                                                   // a decoder unit's real parts, as on a UNet (unet.js buildParts)
      const o = buildParts({i, u: {type: l.type, skip_ch: 0}, layer: {modules: l.modules.map(m => ({name: m.name, params: {weight: m.shape}}))},
        plate: (t, sIn, sOut, fill, edge) => slabBox(0, 0, 0, t, sOut, edge), scene: sc.world, pick: sc.pick});
      for (const q of o.parts) {
        const oid = `part:vae:${i}:${q.m.name}`;
        Object.assign(q.mesh.userData, {oid, partClick: () => parts.click(oid)}); plates.push(q.mesh);
      }
      return {w: o.w, group: o.group, marks: o.marks, items: o.parts.map(q => ({mesh: q.mesh, name: q.m.name, x: q.x, y: q.y}))};
    },
    add: o => sc.world.add(o),
    // every label gives way to those before it (title, then parts, then numbers): one with no free spot is left out, never drawn on another
    label: (pos, text, o) => sc.label(pos, text, {oid: o.oid, cls: o.cls, aria: o.title, under: o.under, ks: /child/.test(o.cls) ? [0, 1.3] : [0],
      prio: /head|ext/.test(o.cls) ? 0 : /child|badge/.test(o.cls) ? 1 : 2, clamp: /head|ext/.test(o.cls)}),
    spot: spotOf,
    rebuild: () => store.emit('sceneExtra'),
    render: () => sc?.requestRender(),
    frame: pts => { placeWords(); const b = new THREE.Box3().setFromPoints(pts); if (phone.matches) b.max.y += (b.max.y - b.min.y) * .22;   // the toolbar lies over the stage's top
      sc.frame(b, new THREE.Vector3(-.28, .2, 1).normalize()); },
    pose: () => sc.pose(),
    fly: q => { placeWords(); sc.fly(q); },
    ran: () => !!run, which: () => done() && which === 'plain' ? 'plain' : 'x', word: () => list.shown == null ? null : run?.tokens?.[list.shown],
  }});
  /** The wires of the folded boxes: words' encoder -> the model's input, last block -> decoder -> picture. */
  function wireBoxes(pictureX) {
    const y = sc.STREAM.y, wire = (a, b) => sc.world.add(lineOf([new THREE.Vector3(a, y, 0), new THREE.Vector3(b, y, 0)], '#cfc9bd', .6));
    const text = spotOf('text'), vae = spotOf('vae'), half = BOX * .23;
    if (parts.open !== 'text') wire(text.x + BOX / 2, -5.8);
    if (parts.open !== 'vae') { wire(sc.xEnd + 6.3, vae.x - BOX / 2); if (pictureX != null) wire(vae.x + BOX / 2, pictureX); }
  }
  store.partAnchor = id => sc?.rect(id) ?? null;
  store.partsEscape = () => parts.escape();
  store.partsFold = () => parts.fold(false);

  on('selection', id => { if (deep && parts.open && /^(mod|resid):/.test(id || '')) parts.fold(false); });    // a block picked: the part folds

  // ---------- the pictures
  const load = url => {
    if (!images.has(url)) {
      if (images.size > (video ? 600 : 200)) images.clear();
      const im = new Image(); im.src = url;
      images.set(url, im.decode().then(() => im, () => { images.delete(url); return null; }));
    }
    return images.get(url);
  };
  const frame = (k, w, i) => load(`/api/dit/frame?step=${k}&which=${w}${video ? `&t=${i}` : ''}&v=${version}`);
  function draw(c, img, map) {
    const g = c.getContext('2d');
    g.fillStyle = '#131312'; g.fillRect(0, 0, PX, PX); g.imageSmoothingEnabled = true;
    if (img) g.drawImage(img, 0, 0, PX, PX);
    else { g.fillStyle = '#7d786f'; g.font = '34px sans-serif'; g.textAlign = 'center'; g.fillText(busy ? 'waiting for the run' : run ? 'no picture' : 'no picture yet', PX / 2, PX / 2 + 10); }
    if (img && map) {
      g.fillStyle = 'rgba(10, 10, 10, .45)'; g.fillRect(0, 0, PX, PX);
      g.imageSmoothingEnabled = false;
      g.drawImage(heat(map.w, map.h, map.v, t => Math.round(225 * Math.pow(t, 1.2))), 0, 0, PX, PX);
    }
    g.strokeStyle = '#8b867c'; g.lineWidth = 6; g.strokeRect(3, 3, PX - 6, PX - 6);
  }
  function wordMap() {
    const i = list.shown, m = i == null ? null : wordData?.maps.find(x => x.token === i) ?? wordData?.maps[i];
    return m ? {w: wordData.w, h: wordData.h, v: bytes(m.data)} : null;
  }
  function paintPictures() {
    draw(now, nowImg, wordMap()); draw(ahead, aheadImg);
    if (residWanted && run && residPick?.word == null) {              // the square "Residuals" follows: a thin frame
      const [h, w] = run.grid.slice(-2), r = Math.min(h - 1, residPick?.row ?? h >> 1), c = Math.min(w - 1, residPick?.col ?? w >> 1), g = now.getContext('2d');
      for (const [width, colour] of [[8, '#111'], [4, '#fff']]) { g.lineWidth = width; g.strokeStyle = colour; g.strokeRect(c * PX / w, r * PX / h, PX / w, PX / h); }
    }
    for (const [sel, src] of [['.dt-now', now], ['.dt-ahead', ahead]]) root.querySelector(sel).getContext('2d').drawImage(src, 0, 0);
    scene3d?.paintPictures();
  }
  const stepName = () => !run ? 'picture' : !done() ? `step ${step + 1} of ${nSteps()}` : which === 'plain' ? 'plain, no edits' : which === 'diff' ? 'difference ×4' : edited() ? 'finished, with edits' : 'finished';
  const nowName = () => video && run ? `${stepName()}\nframe ${t + 1} of ${run.frames} · latent frame ${latentOf(t) + 1} of ${run.latent_frames}` : stepName();
  const narrow = () => nowName().replaceAll(' · ', '\n');                 // under the 3D picture and on the floating card: as wide as the picture
  const named = () => { root.querySelector('.dt-now').setAttribute('aria-label', `Picture: ${nowName().replace('\n', ', ')}`); root.querySelector('figcaption').textContent = phone.matches ? nowName() : narrow(); scene3d?.names(); };

  /** [front, back] picture of frame i at the shown step (i is not used for an image). */
  async function pictures(i) {
    let a;
    if (done() && which !== 'x') {
      const [x, plain] = await Promise.all([frame(-1, 'x', i), frame(-1, 'plain', i)]);
      if (!plain) { if (which !== 'x') { toast('No plain picture for this run: generate again with the Stack on', 'error'); which = 'x'; barRead(); } a = x; }
      else a = which === 'plain' ? plain : x && difference(x, plain);
    } else a = await frame(done() ? -1 : step, 'x', i);
    return [a, await frame(mapStep(), 'x0', i)];
  }
  async function showStep() {
    const my = ++picTok;
    if (!run) { nowImg = aheadImg = null; paintPictures(); return; }
    const [a, b] = await pictures(t);
    if (my !== picTok || dead) return;                                // a late answer: the slider has moved on
    nowImg = a; aheadImg = b;
    named(); paintPictures(); loadMaps();
  }

  // ---------- the clip: every frame of the shown step is fetched first, then the loop only redraws
  function frameRead() {
    if (!framesRow) return;
    framesRow.hidden = save.hidden = !run;
    if (!run) return;
    fslider.max = run.frames; fslider.value = t + 1;
    fread.textContent = `${t + 1} of ${run.frames}`;
    fslider.setAttribute('aria-valuetext', `frame ${t + 1} of ${run.frames}`);
    const p = framesRow.querySelector('[data-c=play]'); p.textContent = clipOn ? '⏸' : '▶'; p.setAttribute('aria-label', clipOn ? 'Pause the video' : 'Play the video');
    named();
  }
  function tick() {
    if (!clipOn || dead || !run) return;
    const key = `${version}|${step}|${which}`;
    if (key !== clipKey) {
      clipKey = key; clipSet = null;
      Promise.all(Array.from({length: run.frames}, (_, i) => pictures(i))).then(all => { if (key === clipKey) clipSet = all; });
    } else if (clipSet) {
      t = (t + 1) % run.frames; [nowImg, aheadImg] = clipSet[t]; picTok++;
      frameRead(); paintPictures(); loadMaps();
    }
    clipTimer = setTimeout(tick, 1000 / run.fps);
  }
  function stopClip() { clearTimeout(clipTimer); clipOn = false; clipKey = ''; clipSet = null; frameRead(); }
  function startClip() { if (!run || !video || document.hidden) return; stopPlay(); clipOn = true; clipKey = ''; frameRead(); tick(); }
  function goFrame(i) {
    if (!run) return;
    stopClip(); t = Math.max(0, Math.min(lastT(), i)); frameRead();
    clearTimeout(goTimer); goTimer = setTimeout(showStep, 30);
  }
  function saveClip() {
    const w = done() && which === 'plain' ? 'plain' : 'x';
    Object.assign(document.createElement('a'), {href: `/api/dit/clip?which=${w}&v=${version}`, download: `video-seed${run.seed}${w === 'plain' ? '-plain' : ''}.webp`}).click();
  }
  framesRow?.addEventListener('click', e => {
    const c = e.target.closest('button')?.dataset.c;
    if (c === 'play') clipOn ? stopClip() : startClip();
    else if (c) goFrame(t + (c === 'next' ? 1 : -1));
  });
  fslider?.addEventListener('input', () => goFrame(+fslider.value - 1));
  document.addEventListener('visibilitychange', () => { if (document.hidden && clipOn) stopClip(); }, {signal: abort.signal});

  // ---------- maps of the blocks and of the words
  const ask = url => {
    if (!answers.has(url)) {
      if (answers.size > 100) answers.clear();
      answers.set(url, api(url).catch(e => { answers.delete(url); toast(e.message, 'error'); return null; }));
    }
    return answers.get(url);
  };
  async function loadMaps() {
    if (!run) return;
    fetchResid();
    if (mapsBusy) { mapsAgain = true; return; }                       // video: one request at a time, else a playing clip asks faster than the model answers
    mapsBusy = video;
    const k = mapStep(), n = st.structure?.layers?.length || 1, v = version, f = video ? `&f=${latentOf(t)}` : '';
    const [m, w] = await Promise.all([ask(`/api/dit/maps?step=${k}${f}&v=${v}`), ask(`/api/dit/words?step=${k}&layers=0-${n - 1}${f}&v=${v}`)]);
    mapsBusy = false;
    if (dead) return;
    if (k === mapStep() && v === version && (m !== mapData || w !== wordData)) { mapData = m; wordData = w; scene3d?.paintMaps(); paintPictures(); }
    if (mapsAgain) { mapsAgain = false; loadMaps(); }
  }

  // ---------- the words
  list = wordList(wordBox, () => {
    paintPictures(); parts.paintFaces(); scene3d?.requestRender();
    if (list.kept !== keptWord) { keptWord = list.kept; residPick = keptWord == null ? null : {word: keptWord}; fetchResid(); paintPictures(); }
  });
  const buildWords = () => {
    const tokens = run?.tokens || [];
    list.set(tokens, 'where the picture looks at it');
    words.hidden = !tokens.length;
    [...wordBox.children].forEach((b, i) => b.classList.toggle('tpl', templated(tokens, i)));
    all.hidden = !wordBox.querySelector('.tpl');
  };

  // ---------- "Residuals": the stream after every block at one token (scene.js draws the tiles)
  let residWanted = false, residPick = null, keptWord = null, residData = null, residKey = '', residBusy = false;
  function residAsk() {
    const [h, w] = run.grid.slice(-2), k = mapStep();
    const p = residPick?.word != null && residPick.word < run.tokens.length && !own.cross ? {word: residPick.word} : {row: Math.min(h - 1, residPick?.row ?? h >> 1), col: Math.min(w - 1, residPick?.col ?? w >> 1)};
    const at = p.word != null ? `word “${String(run.tokens[p.word]).trim() || '␣'}”` : `square (${p.row}, ${p.col})`;
    return {url: `/api/dit/resid?step=${k}&${new URLSearchParams(p)}`, note: `residual stream at ${at} · step ${k + 1}`};
  }
  async function fetchResid() {
    if (!residWanted || !run || video || busy || residBusy) return;
    const {url, note} = residAsk(), key = `${version}|${url}|${JSON.stringify([st.stack, st.loraState])}`;
    if (key === residKey) return;
    residBusy = true;
    let d;
    try { d = {...await api(url), note}; }
    catch (e) { d = {note: /^not found$/i.test(e.message) ? 'Residuals: restart the server first' : `Residuals: ${e.message}`}; }
    residBusy = false;
    if (dead) return;
    residData = d; residKey = key;
    if (residWanted) store.emit('sceneExtra');                          // scene.js draws them; if another token was picked meanwhile, it is asked next
  }

  // ---------- a picture token -> the position number a Stack edit uses
  document.addEventListener('focusin', e => { if (e.target.name === 'positions') positions = e.target; }, {signal: abort.signal});
  function pickToken(u, v) {                                          // u, v in 0..1 from the top left of the picture
    if (!run?.grid) return;
    const [h, w] = run.grid.slice(-2), r = Math.max(0, Math.min(h - 1, Math.floor(v * h))), c = Math.max(0, Math.min(w - 1, Math.floor(u * w)));
    residPick = {row: r, col: c}; fetchResid(); paintPictures();
    const pos = (own.cross ? 0 : run.tokens.length) + (video ? latentOf(t) * h * w : 0) + r * w + c, at = video ? ` of latent frame ${latentOf(t) + 1}` : '';     // with cross-attention the stream holds no prompt tokens
    if (positions?.isConnected && !positions.disabled) {
      const have = positions.value.split(',').map(s => s.trim()).filter(s => /^-?\d+$/.test(s));
      positions.value = [...new Set([...have, String(pos)])].join(',');
      positions.dispatchEvent(new Event('input', {bubbles: true})); positions.dispatchEvent(new Event('change', {bubbles: true}));
      toast(`Square (${r},${c})${at} = position ${pos}, added to positions`, 'ok');
    } else {
      navigator.clipboard?.writeText(String(pos)).catch(() => {});
      toast(`Square (${r},${c})${at} = position ${pos} (copied)`, 'ok');
    }
  }
  root.querySelector('.dt-now').addEventListener('click', e => { const r = e.target.getBoundingClientRect(); pickToken((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height); });

  // ---------- the bar
  function estimate() {
    const steps = Math.max(1, +form.elements.steps.value || 1);
    if (!run?.step_seconds) { est.textContent = 'The first prompt takes longer: the text encoder has to be read.'; return; }
    const size = +form.elements.size.value, frames = video ? +form.elements.frames.value : 0;
    const cost = (px, g, n) => (3 + (px / 256) ** 2 * (video ? (latentOf(n - 1) + 1) / 3 : 1)) * (g > 1 ? 2 : 1);      // unpacking weights costs the same at every size
    const per = run.step_seconds * cost(size, video ? 1 : +form.elements.guidance.value, frames) / cost(run.size, run.guidance, run.frames), twice = st.stack.some(i => i.enabled), s = per * steps * (twice ? 2 : 1);
    est.textContent = `About ${s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`} (${+per.toFixed(1)} s per step at ${size} px${video ? `, ${frames} frames` : ''}${twice ? ', with and without the Stack' : ''})`;
  }
  function barRead() {
    stepsRow.hidden = !run;
    if (!run) return;
    slider.max = nSteps(); slider.value = step;
    read.textContent = done() ? 'finished' : `step ${step + 1} of ${nSteps()}`;
    slider.setAttribute('aria-valuetext', read.textContent);
    const p = root.querySelector('[data-b=play]'); p.textContent = playTimer ? '⏸' : '▶';
    const g = gone();
    if (g) which = 'plain'; else if (wasGone) which = 'x';
    if (g !== wasGone) { wasGone = g; queueMicrotask(() => { showStep(); parts?.reload(); }); }
    seg.hidden = !edited() || g;
    goneNote.hidden = !g;
    seg.querySelectorAll('button').forEach(b => { const onIt = done() && b.dataset.w === which; b.classList.toggle('on', onIt); b.setAttribute('aria-pressed', String(onIt)); });
    frameRead(); named();
  }
  function stopPlay() { clearTimeout(playTimer); playTimer = 0; barRead(); }
  function goStep(k) {
    if (!run) return;
    step = Math.max(0, Math.min(nSteps(), k)); barRead();
    clearTimeout(goTimer); goTimer = setTimeout(showStep, 60);
  }
  function togglePlay() {
    if (playTimer) return stopPlay();
    if (!run) return;
    stopClip();
    if (done()) step = -1;
    const tick = async () => {
      step++; barRead();
      await showStep();
      if (done()) stopPlay(); else if (playTimer) playTimer = setTimeout(tick, 320);
    };
    playTimer = setTimeout(tick, 0); barRead();
  }
  stepsRow.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.b === 'play') togglePlay();
    else if (b.dataset.b) { stopPlay(); goStep(step + (b.dataset.b === 'next' ? 1 : -1)); }
    else if (b.dataset.w) { stopPlay(); which = b.dataset.w; step = nSteps(); barRead(); showStep(); parts.reload(); }
  });
  slider.addEventListener('input', () => { const k = +slider.value; stopPlay(); goStep(k); });
  more.addEventListener('click', () => { const open = form.classList.toggle('dt-open'); more.setAttribute('aria-expanded', String(open)); });
  for (const k of ['steps', 'size', 'guidance', 'frames']) form.elements[k]?.addEventListener('input', estimate);
  form.addEventListener('keydown', e => { if (!e.ctrlKey && !e.metaKey) e.stopPropagation(); });

  function progress() {
    go.disabled = busy; go.textContent = busy ? 'Generating…' : 'Generate';
    jobEl.hidden = !busy; est.hidden = busy;
    if (!busy) return;
    const p = Math.round((job?.progress || 0) * 100);
    jobEl.querySelector('i').style.width = `${p}%`;
    jobEl.querySelector('.dt-jobtext').textContent = [job?.desc || 'starting', `${p}%`, job?.eta ? `${Math.round(job.eta)} s left` : ''].filter(Boolean).join(' · ');
    jobEl.querySelector('.dt-cancel').disabled = !job?.id;
  }
  form.addEventListener('submit', async e => {
    e.preventDefault();
    if (busy) return;
    const f = form.elements, num = k => f[k].value.trim() === '' ? first(k) : +f[k].value;
    const inputs = {prompt: f.prompt.value, ...(video ? {frames: +f.frames.value} : {negative: f.negative.value, guidance: num('guidance')}), size: +f.size.value, steps: num('steps'), seed: num('seed'), compare_stack: true};
    busy = true; job = null; stopPlay(); stopClip(); progress();
    try {
      await runTool(tool, inputs, j => { job = j; if (!dead) progress(); });
    } catch (err) { toast(/cancel/i.test(err.message) ? 'Generation cancelled' : err.message, /cancel/i.test(err.message) ? '' : 'error'); }
    busy = false; if (!dead) { progress(); await refresh(); if (run && !nowImg) showStep(); }
  });
  jobEl.querySelector('.dt-cancel').addEventListener('click', () => job?.id && cancelJob(job.id).catch(e => toast(e.message, 'error')));

  async function refresh() {
    const my = ++stateTok;
    let s; try { s = await api('/api/dit/state'); } catch { return; }
    if (my !== stateTok || dead) return;
    const key = s.run ? `${s.version}.${JSON.stringify(s.run)}` : '';
    if (key === refresh.key) return;
    refresh.key = key;
    const fresh = !run, made = (s.version ?? 0) !== version;
    if (made) { stopClip(); t = 0; }
    run = s.run; version = s.version ?? 0;
    images.clear(); answers.clear(); mapData = wordData = null;
    if (run) {
      step = run.steps; which = 'x';
      if (fresh) for (const k of keys) form.elements[k].value = run[k] ?? first(k);
    }
    buildWords(); placeWords(); estimate(); barRead(); showStep(); scene3d?.paintMaps();
    if (run) parts.refresh(key);
    if (run && made && !matchMedia('(prefers-reduced-motion: reduce)').matches) startClip();      // a new video plays by itself
  }

  // ---------- the 3D part: scene.js calls build() inside its own build
  store.sceneExtra = {
    build(helpers) {
      const {world, label, pick, modelOnly, detail, xEnd, layout, SLAB, STREAM, requestRender, legend} = helpers;
      const S = Math.max(18, Math.min(56, xEnd * .13)), G = gapOf(xEnd), front = -6 - G - S / 2, back = xEnd + 7 + G + S / 2;
      const board = (c, x, oid) => {
        const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
        const s = new THREE.Sprite(new THREE.SpriteMaterial({map: tex, toneMapped: false, fog: false}));
        s.scale.set(S, S, 1); s.position.set(x, S / 2 + 1, 0); s.userData = oid; world.add(s); pick.push(s);
        return s;
      };
      const small = phone.matches;                      // a phone shows the pictures in the card only
      const pics = small ? [] : [board(now, front, {aria: 'The picture at this step: click a square for its position number', click: uv => pickToken(uv.x, 1 - uv.y)}),
        board(ahead, back, {aria: 'The picture the model is heading for (its prediction of the finished picture)'})];
      modelOnly.push(...pics);                                          // closer in they would fill the screen: the card shows them there
      sc = {...helpers, high: Math.max(SLAB.h, S + 2)}; plates = [];
      // an unfolded part takes the line: its picture gives way (the card has both); the decoder's row ends at the finished picture
      const opened = parts.ready ? parts.open : null;
      if (opened === 'text') pics[0]?.scale.set(0, 0, 0);
      if (opened === 'vae') {
        pics[1]?.scale.set(0, 0, 0);
        const end = spotOf('vae').end;
        if (pics[0] && end) { pics[0].position.copy(end); pics[0].scale.set(PICTURE, PICTURE, 1); }
      }
      const name = small ? null : label(new THREE.Vector3(front, 0, 0), narrow(), {cls: 'dt-name', under: true, when: l => l === 'model' && !parts.open});
      if (!small) label(new THREE.Vector3(back, S + 2, 0), 'heading for', {cls: 'dt-name', when: l => l === 'model' && !parts.open});
      const faces = [], face = (i, w, h, pos, turn) => {
        const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({side: THREE.DoubleSide, toneMapped: false, transparent: true, opacity: .94}));
        m.position.copy(pos); m.rotation.y = turn; m.raycast = () => {}; m.visible = false; m.userData.block = i; world.add(m); faces.push(m);
        return m;
      };
      for (const [i, lay] of Object.entries(layout)) {
        const x = (lay.x0 + lay.x1) / 2;
        modelOnly.push(face(+i, 13.4, 13.4, new THREE.Vector3(x - SLAB.w / 2 - .06, STREAM.y, 0), -Math.PI / 2));        // on the plate, seen from the front end
        const up = face(+i, 7, 7, new THREE.Vector3(x, STREAM.y + 17, 0), 0);                                            // Layer view: a tile above the block
        delete up.raycast; pick.push(up); detail.push(up);                                                               // its squares can be picked, as on the front picture
        Object.assign(up.userData, {up: true, click: uv => pickToken(uv.x, 1 - uv.y), aria: 'What this block adds to each square · click a square to follow it'});
      }
      const paintMaps = () => {
        for (const m of faces) {
          const b = mapData?.blocks?.find(x => x.index === m.userData.block);
          m.userData.empty = !b;
          if (!b) { m.visible = false; continue; }
          const tex = new THREE.CanvasTexture(heat(b.w, b.h, bytes(b.data)));
          tex.magFilter = THREE.NearestFilter; tex.colorSpace = THREE.SRGBColorSpace;
          m.material.map?.dispose(); m.material.map = tex; m.material.needsUpdate = true;
          m.visible = m.userData.on ?? false;                 // set by level(), after this build
        }
        requestRender();
      };
      scene3d = {
        requestRender,
        paintPictures() { pics.forEach(p => { p.material.map.needsUpdate = true; }); requestRender(); },
        paintMaps,
        names() { if (name) name.textContent = narrow(); requestRender(); },
        front: pics[0], faces, S,
        boxes: small ? [] : [new THREE.Box3(new THREE.Vector3(front - S * 1.05, -2, -1), new THREE.Vector3(front + S / 2, S + 1, 1)),       // room for the words beside the picture
          new THREE.Box3(new THREE.Vector3(back - S / 2, -2, -1), new THREE.Vector3(back + S / 2, S + 1, 1))],
      };
      legend.push({title: video ? 'The video' : 'The picture', rows: [
        ['linear-gradient(90deg,#6a4a24,#f3c46d,#ffecc4)', 'Golden map', `on a block: what it adds to each square of the ${video ? 'shown frame’s latent frame' : 'picture'} at this step (brighter = more; each block has its own scale)`],
        ...(own.cross ? [['#43303a', 'Pink plate attn2', 'what the prompt adds (site cross_out); attn1 is the video looking at itself']] : []),
        ...(video ? [['#8b867c', 'Latent frame', 'the model works on a few frames together: one map serves them all']] : []),
        ['#8b867c', 'Front picture', video ? 'the shown frame at this step, with the prompt\'s words beside it: hover a word to see where the video looks at it, click to keep it' : 'the picture at this step, with the prompt\'s words beside it: hover a word to see where the picture looks at it, click to keep it'],
        ['linear-gradient(90deg,#5aa9e6,#222,#f28c38)', 'Residual tile', video ? 'language and image models only for now' : 'with “Residuals: on”, the row above: the stream after each block at one square (click one on the front picture or on a map) or at one picked prompt word; orange and blue are the two signs'],
        ['#8b867c', 'Back picture', video ? 'the same frame of what the model is heading for: its guess at the finished video' : 'what the model is heading for: its guess at the finished picture']]});
      parts.build(); placeWords();
      if (parts.ready) wireBoxes(small ? null : back - S / 2);
      legend.push(...parts.legend());
      const mapNote = new THREE.Vector3(-1, STREAM.y + 16, 0);       // scene.js keeps it at the left end of the maps
      label(mapNote, 'what each block\nchanges', {cls: 'wire dt-cap', end: true, prio: 2, ks: [0], when: l => l !== 'model' && !!mapData});
      paintMaps(); requestAnimationFrame(() => { if (!dead) paintPictures(); });
      return {top: STREAM.y + 16, mapNote, boxes: [...scene3d.boxes, ...(small ? plates.map(m => new THREE.Box3().setFromObject(m)) : [])]};
    },
    /** After the level of detail was applied: a face with no map stays hidden. */
    level(model, opened) {
      if (deep === model) {
        deep = !model; placeWords();
        if (deep && parts.open) setTimeout(() => !dead && parts.fold(false));       // a block was opened: the unfolded part gives the line back
      }
      if (opened != null && parts.open) setTimeout(() => !dead && parts.fold(false));
      // the opened block's own map would lie behind its heads
      for (const m of scene3d?.faces || []) { m.userData.on = m.visible; if (m.userData.empty || (m.userData.up && m.userData.block === opened)) m.visible = false; }
    },
    /** scene.js, at each build: whether "Residuals" is on -> what to draw ({layers, note}), fetching it if needed. */
    resid(on) {
      if (on !== residWanted) { residWanted = on; requestAnimationFrame(() => { if (!dead) paintPictures(); }); }
      if (!on || video) return null;
      if (!run) return {note: 'Residuals need a picture: generate one first'};
      fetchResid();
      return residData ?? {note: 'reading the residual stream…'};
    },
    /** Every drawn frame: the words stay beside the front picture (desktop). */
    frame(camera, W, H) {
      if (inCard() || words.hidden || !scene3d) return;
      const p = scene3d.front.position.clone().project(camera);
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(scene3d.S / 2);
      const q = scene3d.front.position.clone().sub(right).project(camera);
      const left = (q.x + 1) / 2 * W, cy = (1 - p.y) / 2 * H, half = (p.x - q.x) / 2 * W;
      const seen = p.z < 1 && left + 2 * half > 0 && left < W && cy > 0 && cy < H;
      words.style.visibility = seen ? '' : 'hidden';
      if (!seen) return;
      const top = (document.querySelector('#scene .sc-ctl')?.offsetHeight || 36) + 20;
      words.style.maxHeight = `${Math.max(80, H - top - 12)}px`;
      const w = words.offsetWidth, h = words.offsetHeight;
      words.style.transform = `translate(${Math.round(Math.max(8, left - w - 8))}px, ${Math.round(Math.max(top, Math.min(H - h - 8, cy - h / 2)))}px)`;
    },
  };
  store.emit('sceneExtra');

  on('stack', () => { estimate(); barRead(); if (st.model?.kind === 'dit') refresh(); });   // an edit of the VAE alone makes a new picture without a run
  on('jobs', () => { if (!busy && !(st.jobs || []).some(j => j.status === 'running')) refresh(); });
  on('runs', () => refresh());
  window.addEventListener('wb:toolresult', () => refresh(), {signal: abort.signal});
  paintPictures(); placeWords(); estimate(); barRead(); progress(); refresh();

  return {destroy() {
    dead = true; abort.abort(); offs.forEach(f => f()); dockSize.disconnect();
    clearTimeout(playTimer); clearTimeout(goTimer); clearTimeout(clipTimer); clipOn = false;
    store.sceneExtra = null; scene3d = null; parts.destroy(); store.partAnchor = store.partsEscape = store.partsFold = null;
    root.remove(); words.remove(); el.classList.remove('dit-on'); el.style.removeProperty('--dt-h');
    store.emit('sceneExtra');
  }};
}
