// Model files opened view-only (docs/PLAN_1.2.1.md): the library list and folders, the Part menu, the "view only" mark, the plan of an
// opened group in the 3D scene and the block / file inspector. The blocks themselves are drawn by scene.js from the same node format as text models.
import {api, post, runTool} from './api.js';
import {store, poll, loadStructure} from './store.js';
import {esc, toast, shortModel} from './ui.js';

export const isFile = () => store.state.structure?.kind === 'file';
export const GROUPS = {attn: 'attention', cross: 'cross-attention', mlp: 'MLP', mod: 'modulation', norm: 'norms', conv: 'convolutions', act: 'activations', other: 'other tensors'};
export const groupName = n => ({cross_attn: 'cross-attn', mod: 'modulation'})[n] ?? n;
/** The draw kind of a group follows its name, so cross-attention and modulation get their own look. */
export function prepareFile(s) {
  for (const l of s.layers || []) {
    l.adds_after = [];                                   // nothing is measured in a file: no "added to the stream" rings
    for (const m of l.modules || []) {
      m.kind = m.name === 'cross_attn' ? 'cross' : ['attn', 'mlp', 'mod', 'norm'].includes(m.name) ? m.name : 'other';
      for (const c of m.children || []) if (c.params?.weight) c.params = {weight: c.params.weight, ...c.params};      // the weight before its bias: lists, views, boxes
    }
  }
  return s;
}
export const blockTag = i => { const s = String(store.state.structure?.layers?.[i]?.label ?? i).replace(/^downsamples /, 'down ').replace(/^upsamples /, 'up '); return /^\d/.test(s) ? `B${s}` : s; };
/** A child's name inside its group: 'attn.to_out.0' -> 'to_out.0' */
export const inGroup = (name, group) => name.startsWith(group + '.') ? name.slice(group.length + 1) : name;
export const fileName = src => String(src ?? '').split(/[\\/]/).filter(Boolean).pop()?.replace(/\.(safetensors|gguf)$/i, '') ?? '';
const shapeOf = s => `[${(s || []).join(' × ')}]`;
/** the weight's shape, naming what else the entry holds: '[96 × 96] + bias' */
const shapeText = params => { const [first, ...more] = Object.keys(params || {}); return first ? `${shapeOf(params[first])}${more.map(k => ` + ${k}`).join('')}` : ''; };
const count = n => n >= 1e9 ? `${(n / 1e9).toFixed(2)} B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)} k` : `${n}`;
const sizeText = gb => gb == null ? '' : gb >= 1 ? `${(+gb).toFixed(1)} GB` : `${Math.max(1, Math.round(gb * 1000))} MB`;
/** format -> bytes (or a list) as names, the largest first */
export const formatList = f => !f ? [] : Array.isArray(f) ? f : typeof f === 'string' ? [f] : Object.entries(f).sort((a, b) => b[1] - a[1]).map(e => e[0]);
export const fileFacts = m => [m.file_kind, m.arch, `${m.n_layers} block${m.n_layers === 1 ? '' : 's'}`, sizeText(m.size_gb), formatList(m.formats).slice(0, 2).join(' + ')].filter(Boolean);

// ---------------------------------------------------------------- 3D: the tensors of an opened group on a plain grid (columns along the stream, rows above and below it)
export function planFile(mm, BAY, extent) {
  const kids = mm.children || []; if (!kids.length) return null;
  const n = kids.length, rows = n <= 1 ? 1 : n <= 8 ? 2 : n <= 24 ? 4 : 6, ys = {1: [1], 2: [1, -1], 4: [2, 1, -1, -2], 6: [3, 2, 1, -1, -2, -3]}[rows].map(k => k * BAY.lift);
  const long = Math.max(...kids.map(c => inGroup(c.name, mm.name).length)), step = Math.max(4.2, Math.min(9, long * .36));
  const nodes = kids.map((c, i) => { const y = ys[i % rows]; return {key: c.name, c, role: 'proj', u: BAY.padL + 1.6 + Math.floor(i / rows) * step, y, z: 0, w: BAY.th, h: 1.5, d: 1.8, col: 0, under: y < 0}; });
  const edges = kids.flatMap(c => [{a: 'tap', b: c.name, stage: 0, str: .35}, {a: c.name, b: 'ring', stage: 2, str: .35}]);
  const e = extent(nodes);
  return {nodes, edges, W: BAY.padL + 1.6 + (Math.ceil(n / rows) - 1) * step + 2 + BAY.padR, cols: 2, stages: 2, ...e, hi: e.hi + 1.6};   // room above for the title (below, it would sit among the names)
}
/** The parameter a block box shows in "see through: weights": its own, or the first matrix of the group. */
export function fileWeight(L, path) {
  const mods = store.state.structure?.layers?.[L]?.modules || [], g = mods.find(m => m.name === path);
  const kids = g ? g.children || [] : mods.flatMap(m => m.children || []).filter(c => c.name === path);
  const c = kids.find(x => x.params?.weight?.length >= 2) ?? kids.find(x => x.params?.weight) ?? kids.find(x => Object.keys(x.params || {}).length);
  return c ? `model.layers.${L}.${c.name}.${c.params.weight ? 'weight' : Object.keys(c.params)[0]}` : null;
}

// ---------------------------------------------------------------- inspector
/** Block ('resid:L'), group or tensor ('mod:L:path') of a file. h = the inspector's helpers. */
export function buildFileBlock(w, p, h) {
  const s = store.state.structure, L = p.layer, l = s.layers?.[L], tag = blockTag(L);
  const all = (l?.modules || []).flatMap(m => (m.children || []).map(c => ({c, g: m.name})));
  const group = p.kind === 'mod' && (l?.modules || []).find(m => m.name === p.path), one = p.kind === 'mod' && !group && all.find(x => x.c.name === p.path);
  h.setTitle(w, p.kind === 'resid' ? `${tag} · block` : `${tag} · ${groupName(p.path)}`);
  const facts = h.section(w, 'Facts');
  if (!l || (p.kind === 'mod' && !group && !one)) { facts.insertAdjacentHTML('beforeend', `<p class="muted">${esc(p.path ?? '')} is not in block ${esc(tag)}.</p>`); return; }
  const list = (items, title) => {
    const ch = document.createElement('div'); ch.className = 'insp-children mf-list';
    for (const [label, sub, id, tip] of items) {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'link'; b.title = tip;
      b.innerHTML = `${esc(label)} <span class="faint">${esc(sub)}</span>`; b.onclick = () => store.select(id); ch.append(b);
    }
    h.section(w, title).append(ch);
  };
  const tensors = kids => kids.map(({c, g}) => [inGroup(c.name, g), `${shapeText(c.params)} ${[...new Set(Object.values(c.fmt || {}))].join(' ')}`, `mod:${L}:${c.name}`, Object.values(c.tensors || {}).join('\n')]);
  const view = (c, head) => { for (const [k, shape] of Object.entries(c.params || {})) h.section(w, head ?? 'Weights').append(h.weightView(`model.layers.${L}.${c.name}.${k}`, shape, w)); };
  if (one) {
    const c = one.c, keys = Object.keys(c.params || {});
    facts.insertAdjacentHTML('beforeend', h.kv([['block', esc(`${tag}${l.side ? ` · ${l.side}` : ''}`)], ['group', esc(GROUPS[(l.modules.find(m => m.name === one.g) || {}).kind] ?? one.g)],
      ...keys.flatMap(k => [['tensor', `<code>${esc(c.tensors?.[k] ?? `${l.prefix ?? ''}${c.name}`)}</code>`], ['shape', shapeOf(c.params[k])], ['on disk', esc(c.fmt?.[k] ?? 'unknown')]])]));
    view(c);
    return;
  }
  const kids = group ? all.filter(x => x.g === group.name) : all, n = kids.reduce((a, x) => a + Object.values(x.c.params || {}).reduce((b, sh) => b + sh.reduce((m, d) => m * d, 1), 0), 0);
  facts.insertAdjacentHTML('beforeend', h.kv([['block', esc(`${tag}${l.side ? ` · ${l.side}` : ''}`)], ['in the file', l.prefix ? `<code>${esc(l.prefix)}</code>` : undefined],
    ['tensors', kids.reduce((a, x) => a + Object.keys(x.c.params || {}).length, 0)], ['parameters', count(n)], ['on disk', esc([...new Set(kids.flatMap(x => Object.values(x.c.fmt || {})))].join(', ') || undefined)]]));
  if (!group) return list(l.modules.map(m => [groupName(m.name), `${(m.children || []).length} tensor${(m.children || []).length === 1 ? '' : 's'}`, `mod:${L}:${m.name}`, (m.children || []).map(c => inGroup(c.name, m.name)).join(', ')]), 'Groups');
  list(tensors(kids), 'Tensors');
  const main = kids.find(x => x.c.params?.weight?.length >= 2) ?? kids[0];
  if (main) view(main.c, `Weights · ${inGroup(main.c.name, main.g)}`);
}
/** The model window of a file: its facts and the tensors outside the blocks of this part (click one to see it). */
export function buildFileInfo(w, h) {
  const s = store.state.structure, m = store.state.model;
  h.setTitle(w, fileName(m.source), '<span class="tag">view only</span>');
  h.section(w, 'Facts').insertAdjacentHTML('beforeend', h.kv([['file', `<code>${esc(m.source)}</code>`], ['kind', esc(m.file_kind)], ['architecture', esc(m.arch ?? 'unknown')],
    ['part', esc(m.parts?.find(p => p.id === m.part)?.title ?? m.part ?? undefined)], ['blocks', m.n_layers], ['size', sizeText(m.size_gb)], ['formats', esc(formatList(m.formats).join(', '))]]));
  const rest = s?.rest || [];
  if (rest.length) {
    const sec = h.section(w, `Outside the blocks · ${rest.length} tensor${rest.length === 1 ? '' : 's'}`), box = document.createElement('div'), list = document.createElement('div');
    list.className = 'insp-children mf-list mf-rest scroll';
    for (const t of rest) {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'link'; b.title = `${t.name}\n${shapeOf(t.shape)} ${t.fmt ?? ''}`;
      b.innerHTML = `${esc(t.name)} <span class="faint">${shapeOf(t.shape)} ${esc(t.fmt ?? '')}</span>`;
      b.onclick = () => { list.querySelectorAll('.on').forEach(x => x.classList.remove('on')); b.classList.add('on'); w.tensorReload = [];
        box.replaceChildren(...(t.shape?.length ? [h.weightView(t.name, t.shape, w)] : [Object.assign(document.createElement('p'), {className: 'muted', textContent: 'A single number: nothing to draw.'})])); };
      list.append(b);
    }
    sec.append(list, box);
  }
  runButton(w, h, m.source);
  h.actions(w, [{tool: 'file_report'}, {tool: 'load_model'}]);
}
// what can be run: a VAE of a known layout, or a text-to-image model whose other parts are found. Asked once per opened file.
const RUN = {image_vae: ['Run this VAE', 'Load the file as an image VAE: encode a picture, look inside, edit the latent'],
  dit: ['Run this model', 'Load the file as a text-to-image or text-to-video model: run it from a prompt, look inside, edit']};
const asked = new Map();
function canRun(source) {
  if (!asked.has(source)) asked.set(source, api('/api/modelfile/can_run').catch(() => { asked.delete(source); return null; }));
  return asked.get(source);
}
/** Set the button to what the file can do. -> the parts that are missing, in plain words ('' when none). */
function dress(b, r) {
  const [text, title] = RUN[r.kind], missing = r.missing?.length ? `Missing: ${r.missing.join('; ')}` : '';
  b.textContent = text; b.title = missing || title; b.disabled = !!missing;
  return missing;
}
/** The file's own window: the same button. A refusal is shown under it. */
function runButton(w, h, source) {
  const sec = h.section(w, 'Run it'), b = document.createElement('button'), out = document.createElement('p');
  b.type = 'button'; b.className = 'primary'; out.setAttribute('role', 'status'); sec.hidden = true;
  canRun(source).then(r => {
    if (!RUN[r?.kind]) return;
    sec.hidden = false; const missing = dress(b, r); out.className = 'muted'; out.textContent = missing;
  });
  b.onclick = async () => {
    b.disabled = true; out.className = 'muted'; out.textContent = 'loading…';
    try { await runTool('load_model', {source, run: true}); await poll(); }
    catch (e) { out.className = 'err'; out.textContent = e.message; b.disabled = false; }
  };
  sec.append(b, out);
}

// ---------------------------------------------------------------- library section "Model files"
let data = null, err = '', busy = '', redraw = () => {};
export async function loadModelFiles() {
  try { data = await api('/api/modelfiles'); err = ''; }
  catch (e) { if (e.status !== 404) err = e.message; }       // 404: this server has no model files, the section stays away
  redraw();
}
const norm = p => String(p ?? '').replace(/\\/g, '/').toLowerCase();
const KIND_TITLE = {'image model': 'Image models', 'video model': 'Video models', 'text encoder': 'Text encoders', vae: 'VAEs', lora: 'LoRAs', upscaler: 'Upscalers', other: 'Other'};
/** {count, total, body, open} for the library, or null when the server has no model folders at all. */
export function fileSection(filter) {
  if (!data) return err ? {count: 0, total: 0, body: `<p class="err">${esc(err)}</p>`, open: false} : null;
  const m = store.state.model, cur = m?.loaded && m.kind === 'file' ? norm(m.source) : '';
  const files = data.files.filter(f => !filter || [f.name, f.path, f.kind, f.arch, formatList(f.formats).join(' ')].some(x => String(x ?? '').toLowerCase().includes(filter)));
  const groups = {};
  for (const f of files) (groups[f.kind || 'other'] ??= []).push(f);
  const row = f => {
    const main = formatList(f.formats)[0] ?? '', gb = f.size_gb ?? (f.size != null ? f.size / 1e9 : null), open = norm(f.path) === cur;
    const tip = f.error ? `${f.path}\ncannot be opened: ${f.error}` : `${f.path}\n${[f.arch, f.n_blocks != null && `${f.n_blocks} blocks`, formatList(f.formats).join(', ')].filter(Boolean).join(' · ')}`;
    return `<div class="row mf-row${open ? ' mf-open' : ''}${f.error ? ' mf-bad' : ''}"><button class="main" data-act="mfopen" data-path="${esc(f.path)}" title="${esc(tip)}"${f.error ? ' aria-disabled="true"' : ''}${open ? ' aria-current="true"' : ''}>
      <span class="l1"><span class="rname">${esc(fileName(f.name || f.path))}</span></span>
      <span class="l2 num">${esc([sizeText(gb), main, busy === f.path ? 'opening…' : open ? 'open' : f.error ? 'unreadable' : ''].filter(Boolean).join(' · '))}</span></button></div>`;
  };
  const folders = data.folders.map(d => `<div class="mf-folder"><span title="${esc(d.path)}">&lrm;${esc(d.path)}</span>${d.source === 'user'
    ? `<button class="icon" data-act="mfrm" data-path="${esc(d.path)}" aria-label="Remove folder ${esc(d.path)}" title="Remove this folder from the list (files are not touched)">×</button>` : '<span class="faint" title="set by WB_MODEL_DIRS">env</span>'}</div>`).join('');
  const body = (data.files.length ? '' : `<p class="empty mf-hint">${data.folders.length ? 'No .safetensors or .gguf files in these folders.' : 'Add a folder with .safetensors or .gguf files to look inside them.'}</p>`)
    + Object.entries(groups).map(([k, fs]) => `<div class="sub">${esc(KIND_TITLE[k] ?? k)}</div>${fs.map(row).join('')}`).join('')
    + `<div class="sub">Folders</div>${folders}<form class="mf-add"><input type="text" placeholder="path of a model folder" aria-label="Model folder to add"><button type="submit">add</button></form>`;
  return {count: files.length, total: data.files.length, body, open: !!data.folders.length};
}
async function folder(path, remove) {
  try { await post('/api/modelfiles/folder', {path, ...(remove ? {remove: true} : {})}); } catch (e) { toast(e.message, 'error'); return false; }
  await loadModelFiles(); return true;
}
export async function openFile(path) {
  if (busy) return toast(`still opening ${fileName(busy)}`);
  const f = data?.files.find(x => x.path === path);
  if (f?.error) return toast(`${fileName(path)}: ${f.error}`, 'error');
  busy = path; redraw();
  try { await runTool('load_model', {source: path}); await poll(); } catch (e) { toast(e.message, 'error'); }
  busy = ''; redraw();
}
export const fileActions = {mfopen: d => openFile(d.path), mfrm: d => folder(d.path, true)};
/** Wire the section into the library element; render = redraw the whole library. */
export function initFileLib(libEl, render) {
  let typed = '', focus = false;
  redraw = () => {
    const i = libEl.querySelector('.mf-add input');
    if (i) { typed = i.value; focus = document.activeElement === i; }
    render();
    const j = libEl.querySelector('.mf-add input');
    if (j) { j.value = typed; if (focus) j.focus(); }
  };
  libEl.addEventListener('submit', async e => {
    if (!e.target.classList.contains('mf-add')) return;
    e.preventDefault();
    const i = e.target.querySelector('input'), path = i.value.trim().replace(/^"|"$/g, '');
    if (path && await folder(path)) { const j = libEl.querySelector('.mf-add input'); if (j) j.value = ''; typed = ''; }
  });
  let last = '';                                       // the open file is marked: redraw when it changes
  store.on('model', m => { const k = m?.loaded ? `${m.kind}|${m.source}` : ''; if (k !== last) { last = k; redraw(); } });
  loadModelFiles();
}

// ---------------------------------------------------------------- shell: "view only", the Part menu, controls that need a model that can run
export function initModelFile(sceneEl) {
  const badge = Object.assign(document.createElement('span'), {id: 'view-only', className: 'tag', textContent: 'view only', hidden: true, title: 'A model file: it can be looked at but not run'});
  const run = Object.assign(document.createElement('button'), {id: 'run-vae', type: 'button', className: 'primary', hidden: true});
  const lack = Object.assign(document.createElement('span'), {id: 'run-missing', className: 'muted', hidden: true});
  document.getElementById('model-name').after(badge, run, lack);
  run.onclick = async () => {
    const text = run.textContent;
    run.disabled = true; run.textContent = 'loading…';
    try { await runTool('load_model', {source: store.state.model.source, run: true}); await poll(); } catch (e) { toast(e.message, 'error'); }
    run.disabled = false; run.textContent = text;
  };
  let open = '';                                       // the file the button was dressed for
  async function offer(m) {
    const source = m?.loaded && m.kind === 'file' ? m.source : '';
    if (source === open) return;
    open = source; run.hidden = lack.hidden = true;
    if (!source) return asked.clear();                 // parts may have been added when the file is opened again
    const r = await canRun(source);
    if (open !== source) return;
    if (!r) { open = ''; return; }                     // no answer: ask again at the next poll
    if (!RUN[r.kind]) return;
    lack.textContent = lack.title = dress(run, r); run.hidden = false; lack.hidden = !lack.textContent;
  }
  const part = Object.assign(document.createElement('select'), {className: 'sc-part', hidden: true});
  part.setAttribute('aria-label', 'Part of the file'); part.title = 'Which list of blocks is shown';
  sceneEl.querySelector('.sc-seg').after(part);
  part.addEventListener('change', async () => {
    part.disabled = true;
    try { await post('/api/model/part', {part: part.value}); await loadStructure(); await poll(); } catch (e) { toast(e.message, 'error'); }
    part.disabled = false; part.blur();
  });
  const top = document.getElementById('app');
  const off = [document.getElementById('btn-resid'), sceneEl.querySelector('[data-act=trace]')].map(b => ({b, title: b.title}));
  const lvl = [...sceneEl.querySelectorAll('[data-lvl]')], lvlTitles = lvl.map(b => b.title), see = document.getElementById('btn-see'), seeTitle = see.title;
  let was = false;
  store.on('structure', s => {
    const on = s?.kind === 'file', parts = on ? s.model?.parts || [] : [];
    part.hidden = parts.length < 2;
    part.innerHTML = parts.map(p => `<option value="${esc(p.id)}"${p.id === s.part ? ' selected' : ''}>${esc(p.title || p.id)} (${p.n})</option>`).join('');
    top.classList.toggle('view-only', on);
    if (!on && !was) return;                           // nothing of ours to undo: other modules own these buttons
    was = on;
    off.forEach(o => { o.b.disabled = on; o.b.title = on ? 'needs a model that can run' : o.title; });
    lvl.forEach((b, i) => { b.title = on ? ['All blocks (−)', 'A few blocks in detail', 'The tensors of the selected group (+ or double-click)'][i] : lvlTitles[i]; });
    see.title = on ? 'See through: blocks → weights → blocks (neuron activity needs a model that can run)' : seeTitle;
  });
  store.on('model', m => {
    const on = !!m?.loaded && m.kind === 'file', b = document.getElementById('model-name');
    badge.hidden = !on; b.classList.toggle('file', on); offer(m);
  });
}
export const modelTitle = m => m.kind === 'file' ? fileName(m.source) : shortModel(m.source);
