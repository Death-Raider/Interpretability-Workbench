// Left rail (live state: what is applied now), right rail (library: what exists) and the top-bar History popover.
// Reads store.state only; mutating calls (toggle/remove/detach/cancel/clear) happen only inside click handlers.
import {post, del, cancelJob, toggleEdit, removeEdit} from './api.js';
import {unitsText, store, editClass, stackWhere, stackSite, poll, loadDatasets, kindOk, modelKind, stepsText, unitOf} from './store.js';
import {$, esc, toast, confirmDialog, shortModel, ago} from './ui.js';
import {fileSection, fileActions, initFileLib, fileName, formatList} from './modelfile.js';

const ART_SECTIONS = [  // [key, title, short label, artifact type]
  ['model', 'Saved models', 'Model'], ['moe_patch', 'MoE training', 'MoE'], ['transcoder', 'Transcoders', 'TC'], ['clt', 'Cross-layer transcoders', 'CLT'], ['crosscoder', 'Crosscoders', 'CC'], ['sae', 'SAEs', 'SAE'], ['vae', 'VAEs', 'VAE'], ['lora', 'LoRAs', 'LoRA'],
  ['vector', 'Vectors', 'Vec'], ['dataset', 'Datasets', 'Data'], ['acts', 'Activations', 'Acts'], ['graph', 'Graphs', 'Graph'],
  ['snapshot', 'Snapshots', 'Snap'], ['trajectory', 'Trajectories', 'Traj'], ['rotation', 'Rotations', 'Rot'], ['stack', 'Saved stacks', 'Stack'], ['tools', 'Tools', 'Tools'],
];
const EYE_TYPES = ['transcoder', 'clt', 'crosscoder', 'sae', 'vae', 'graph', 'trajectory', 'rotation'];
let filesOpen = null;           // null = as the server says (open once a folder is set)
const openLib = new Set(['model', 'moe_patch', 'transcoder', 'clt', 'crosscoder', 'sae', 'vae', 'lora']);
const openLive = new Set(['stack', 'model', 'loras', 'jobs']);
let filter = '';
let datasets = [];
let picks = [];               // run ids ticked for diff (max 2)

const layersText = ls => !Array.isArray(ls) ? '' : ls.length <= 4 ? 'L' + ls.join(',') : `${ls.length} layers`;
const srcLayer = s => Array.isArray(s) ? s[0] : (s && typeof s === 'object') ? s.layer : parseInt(s, 10);
const fmtEta = s => s < 90 ? `${Math.round(s)}s` : `${Math.round(s / 60)}min`;

/** Compact real metadata for an artifact row; fields that are absent are simply omitted. */
function artMeta(a) {
  const m = a.meta || {};
  const site = m.site ? ` ${m.site}` : '';
  const d = m.d_sae ? `d_sae ${m.d_sae}` : '';
  const parts = [];
  const P = st => String(st || '').startsWith('vis_') ? 'V' : 'L';   // vision-encoder blocks are V<k>, LM layers L<k>
  switch (a.type) {
    case 'transcoder': parts.push(m.layer != null && `${P(m.in_site)}${m.layer} ${m.in_site || ''}→${m.out_layer != null && m.out_layer != m.layer ? `${P(m.out_site)}${m.out_layer} ` : ''}${m.out_site || ''}`, m.skip && 'skip', d); break;
    case 'clt': parts.push(Array.isArray(m.layers) && `L${m.layers[0]}–L${m.layers.at(-1)}`, d, m.k && `k ${m.k}`); break;
    case 'sae': parts.push(m.layer != null && `${P(m.site)}${m.layer}${site}`, d); break;
    case 'vae': {
      const ev = m.heldout_explained_variance ?? m.val_explained_variance, out = m.out_site && m.out_site !== 'same' ? m.out_site : m.in_site, other = m.out_layer >= 0 && m.out_layer != m.layer;
      const s = store.state.structure, at = (site, l) => m.modality !== 'unet' ? `${P(site)}${l}` : (a.model === s?.model?.source && unitOf(l)?.label) || `unit ${l}`;      // a UNet's "layers" are named units
      parts.push(m.layer != null && `${at(m.in_site, m.layer)} ${m.in_site || ''}${other || out !== m.in_site ? `→${other ? `${at(out, m.out_layer)} ` : ''}${out}` : ''}`,
        m.d_in && `${m.d_in} → ${m.d_lat}`, ev != null && `EV ${(+ev).toFixed(2)}`); break;
    }
    case 'crosscoder': {
      const src = Array.isArray(m.sources) ? m.sources : [];
      const ls = [...new Set(src.map(srcLayer).filter(Number.isFinite))];
      parts.push(src.length && `${src.length} sources`, ls.length && layersText(ls), d); break;
    }
    case 'lora': parts.push(m.image ? [m.n_unet && `UNet ${m.n_unet}`, m.n_text_encoder && `text encoder ${m.n_text_encoder}`].filter(Boolean).join(' + ') + ' modules' : layersText(m.layers),
      m.rank && `r${m.rank}`, m.image ? m.format : m.mode); break;
    case 'model': parts.push(m.model_type, m.experts && `${m.experts} experts`, m.top_k && `top-${m.top_k}`, m.layers && `${m.layers} layers`); break;
    case 'moe_patch': parts.push(m.targets, m.eval_loss_after != null && `loss ${m.eval_loss_before}→${m.eval_loss_after}`); break;
    case 'vector': parts.push(m.layer != null && `${P(m.site)}${m.layer}${site}`, m.d && `d ${m.d}`); break;
    case 'acts': parts.push(m.layer != null && `${P(m.site)}${m.layer}${site}`, m.n_rows && `${m.n_rows} rows`); break;
    case 'graph': parts.push(m.src_layer != null && `${P(m.src_site)}${m.src_layer}→${P(m.dst_site)}${m.dst_layer}`, m.method); break;
    case 'stack': parts.push(m.n != null && `${m.n} edit${m.n === 1 ? '' : 's'}`); break;
    case 'wdir': parts.push(layersText(m.layers)); break;
    case 'trajectory': parts.push(m.n_items && `${m.n_items} line set${m.n_items === 1 ? '' : 's'}`, (m.kinds || []).map(k => k === 'lens' ? 'logit lens' : k === 'patch' ? 'patch paths' : 'trajectories').join(' + ')); break;
    case 'rotation': { const ms = Object.values(m.match || {}); parts.push(m.mode === 'adjacent_layers' ? 'adjacent' : 'A→B', layersText(m.layers), ms.length && `match ${Math.round(ms.reduce((x, y) => x + y, 0) / ms.length)}%`); break; }
    default: break;
  }
  const at = ['transcoder', 'clt', 'crosscoder', 'sae'].includes(a.type) ? unitsText(a) : '';
  return [at && `shown at ${at}`, ...parts.filter(p => !at || !/^(L\d|\d+ layers)/.test(p))].filter(Boolean).join(' · ');
}

const matches = (...fields) => !filter || fields.some(f => String(f ?? '').toLowerCase().includes(filter));

// ---------------------------------------------------------------- library rail (right)
function artRow(a) {
  const id = `art:${a.id}`, eye = EYE_TYPES.includes(a.type), on = store.isShown(a);
  return `<div class="row${eye ? ' has-act' : ''}" data-sel="${id}">
    <button class="main" data-act="go" data-id="${id}" title="${esc(a.name)}">
      <span class="l1"><span class="rid num">#${a.id}</span><span class="rname">${esc(a.name)}</span></span>
      <span class="l2 num${a.type === 'vae' || unitsText(a) ? ' wrap' : ''}">${esc(artMeta(a)) || '&nbsp;'}</span></button>
    ${eye ? `<button class="icon eye" data-act="eye" data-aid="${a.id}" aria-pressed="${on}"
      aria-label="Show ${esc(a.name)} in workspace" title="${on ? 'Shown in workspace: click to hide' : 'Show in workspace'}">${on ? '◉' : '○'}</button>` : ''}
  </div>`;
}

function datasetRow(d) {
  const [, name, meta] = /^(.*?)(?: \((.*)\))?$/.exec(d.label || d.value);
  const id = `dataset:${d.value}`;
  return `<div class="row" data-sel="${esc(id)}"><button class="main" data-act="go" data-id="${esc(id)}" title="${esc(d.label)}">
    <span class="l1"><span class="rname">${esc(name || d.value)}</span></span><span class="l2 num">${esc(meta || '')}</span></button></div>`;
}

function toolRows() {
  const groups = {};
  const vlm = !!store.state.model?.vlm;       // the Vision tools only make sense for a vision-language model
  for (const t of Object.values(store.state.tools)) if (kindOk(t) && (vlm || t.group !== 'Vision') && matches(t.name, t.title, t.group, t.desc, t.group === 'Vision' ? 'image picture patch vision encoder projector' : '')) (groups[t.group || 'Other'] ??= []).push(t);
  const n = Object.values(groups).reduce((s, g) => s + g.length, 0);
  const html = Object.entries(groups).map(([g, ts]) => `<div class="sub">${esc(g)}</div>` + ts.map(t => {
    const id = `tool:${t.name}`;
    return `<div class="row" data-sel="${id}" data-tour="tool:${esc(t.name)}"><button class="main" data-act="go" data-id="${id}" title="${esc(t.name)} — ${esc(t.desc)}">
      <span class="l1"><span class="rname">${esc(t.title)}</span>${t.long ? '<span class="tag" title="runs as a background job">job</span>' : ''}</span></button></div>`;
  }).join('')).join('');
  return {n, html};
}

function section(open, key, title, count, total, body) {
  const forced = filter && count > 0, isOpen = forced || (!filter && open.has(key));
  return `<section class="sec" data-key="${key}"><h3><button data-act="sec" data-key="${key}" data-tour="sec:${key}" aria-expanded="${isOpen}">
    <span class="chev" aria-hidden="true">${isOpen ? '▾' : '▸'}</span><span class="st">${esc(title)}</span>
    <span class="cnt num">${filter ? `${count}/${total}` : count}</span></button></h3>
    ${isOpen ? `<div class="sbody">${body || '<p class="empty">none</p>'}</div>` : ''}</section>`;
}

function renderLib(el) {
  const st = store.state, icons = [], secs = [];
  const mf = fileSection(filter);
  if (mf) {
    if (filesOpen === null && mf.open) openLib.add(filesOpen = 'files');
    icons.push(`<button class="ico" data-act="ico" data-key="files" title="Model files (${mf.total})"><b>Files</b><span class="num">${mf.total}</span></button>`);
    if (!filter || mf.count) secs.push(section(openLib, 'files', 'Model files', mf.count, mf.total, mf.body));
  }
  for (const [key, title, short] of ART_SECTIONS) {
    let count, total, body;
    if (key === 'dataset') {
      const rows = datasets.filter(d => matches(d.value, d.label));
      count = rows.length; total = datasets.length; body = rows.map(datasetRow).join('');
    } else if (key === 'tools') {
      const t = toolRows(); count = t.n; total = Object.values(st.tools).filter(t => kindOk(t) && (st.model?.vlm || t.group !== 'Vision')).length; body = t.html;
    } else {
      const all = st.artifacts[key] || [], rows = all.filter(a => matches(a.name, a.id, artMeta(a)));
      count = rows.length; total = all.length; body = rows.map(artRow).join('');
    }
    if (key === 'lora') body = '<button class="clear add" data-act="go" data-id="tool:lora_import" title="Bring in a LoRA: a Hugging Face PEFT folder or repo; for image models also a .safetensors file">Import a LoRA</button>' + (body || '<p class="empty">none</p>');
    icons.push(`<button class="ico" data-act="ico" data-key="${key}" title="${esc(title)} (${total})"><b>${short}</b><span class="num">${total}</span></button>`);
    if (!filter || count) secs.push(section(openLib, key, title, count, total, body));
  }
  const ref = [['tutorial', 'Tutorial', 'Tutor'], ['learning', 'Learn', 'Learn']].filter(([, t]) => matches(t));
  icons.push(...ref.map(([id, t, short]) => `<button class="ico" data-act="go" data-id="${id}" title="${t}"><b>${short}</b></button>`));
  const refRows = ref.map(([id, t]) => `<div class="row" data-sel="${id}"><button class="main" data-act="go" data-id="${id}">
    <span class="l1"><span class="rname">${t}</span></span></button></div>`).join('');
  el.querySelector('.lib-icons').innerHTML = icons.join('');
  el.querySelector('.lib-body').innerHTML = secs.join('') + (refRows ? `<section class="sec"><h3 class="plain">Reference</h3><div class="sbody">${refRows}</div></section>` : '')
    || '<p class="empty">nothing matches the filter</p>';
}

// ---------------------------------------------------------------- live-state rail (left)
function stackRow(iv) {
  const cls = editClass(iv), id = `iv:${iv.id}`, paused = store.state.paused.includes(iv.id);
  const state = iv.enabled ? 'on' : paused ? 'paused' : 'off';
  return `<div class="row has-act2${iv.enabled ? '' : ' off'}" data-sel="${id}">
    <button class="main" data-act="go" data-id="${id}" title="${esc(iv.label || iv.kind)}${iv.kind === 'bypass' ? ' — bypass: this part is skipped, its input passes straight on' : ''}">
      <span class="l1"><span class="tag ${cls}">${esc(iv.kind)}</span><span class="rname">${esc(iv.label || '')}</span></span>
      <span class="l2 num">#${iv.id} · ${stackWhere(iv)} ${esc(stackSite(iv))} ${iv.steps ? ` · steps ${stepsText(iv.steps)}` : ` · pos ${esc(iv.positions ?? 'all')}`}${iv.enabled ? '' : ` · ${state}`}</span></button>
    <button class="icon sw" data-act="ivtoggle" data-iid="${iv.id}" aria-pressed="${iv.enabled}" aria-label="Edit ${iv.id}: ${iv.enabled ? 'on, click to switch off' : 'off, click to switch on'}"
      title="${iv.enabled ? 'On: click to switch off' : 'Off: click to switch on'}">${iv.enabled ? 'on' : 'off'}</button>
    <button class="icon rm" data-act="ivremove" data-iid="${iv.id}" aria-label="Remove edit ${iv.id}" title="Remove from the stack">×</button></div>`;
}

function modelBody(m) {
  if (!m?.loaded) return '<p class="empty">no model loaded</p>';
  const kv = m.kind === 'file' ? [['file', fileName(m.source)], ['kind', m.file_kind], ['arch', m.arch], ['blocks', m.n_layers], ['size', m.size_gb != null ? `${m.size_gb} GB` : null],
    ['format', formatList(m.formats).join(', ')], ['run', 'view only']]
    : m.kind === 'dit' ? [['source', shortModel(m.source)], ['kind', m.video ? 'text to video' : 'text to image'], ['blocks', m.n_layers], ['d_model', m.d_model], ['heads', m.n_heads], ['on the GPU', m.blocks_on_gpu == null ? null : `${m.blocks_on_gpu} blocks`],
    ['from the file', m.blocks_from_file ? `${m.blocks_from_file} blocks, read at every step` : null], ['text encoder', m.text_encoder], ['VAE', m.vae], ['LoRA', m.lora], ['params', m.params_M != null ? `${m.params_M} M` : null], ['device', m.device], ['dtype', m.dtype]]
    : m.kind === 'image_vae' ? [['source', shortModel(m.source)], ['class', m.class], ['kind', 'image VAE'], ['blocks', m.n_layers], ['latent', `${m.latent_channels} channels`], ['channels', `up to ${m.d_model}`],
    ['params', m.params_M != null ? `${m.params_M} M` : null], ['device', m.device], ['dtype', m.dtype]]
    : m.kind === 'unet' ? [['source', shortModel(m.source)], ['class', m.class], ['units', m.n_layers], ['channels', `up to ${m.d_model}`], ['picture', `${[m.sample_size].flat()[0]} px · ${m.in_channels} ch`],
    [m.text ? 'trained with' : 'scheduler', m.scheduler], ['params', m.params_M != null ? `${m.params_M} M` : null], ['device', m.device], ['dtype', m.dtype]]
    : [['source', shortModel(m.source)], ['class', m.class], ['layers', m.n_layers], ['d_model', m.d_model], ['heads', `${m.n_heads} (${m.n_kv_heads} kv)`],
    ['vocab', m.vocab], ['params', m.params_M != null ? `${m.params_M} M` : null], ['device', m.device], ['dtype', m.dtype]];
  return `<button class="main modelbtn" data-act="go" data-id="model" data-sel="model" title="${esc(m.source)}"><dl class="kv num">${
    kv.filter(([, v]) => v != null).map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')}</dl></button>`;
}

function loraRow(l) {
  const id = l?.id ?? l, a = (store.state.artifacts.lora || []).find(x => x.id === +id), sel = `art:${id}`;
  const s = store.state.loraState.find(x => x.id === +id) || {enabled: true, strength: 1}, on = s.enabled;
  return `<div class="row lora-row${on ? '' : ' off'}" data-sel="${sel}"><button class="main" data-act="go" data-id="${sel}">
    <span class="l1"><span class="rid num">#${id}</span><span class="rname">${esc(a?.name || 'unknown artifact')}</span></span>
    <span class="l2 num">${esc(a ? artMeta(a) : '')}${on ? '' : ' · off'}</span></button>
    <label class="lora-strl" title="Strength: multiplies the LoRA's change (1 = as trained)">strength <input type="number" class="lora-str num" step="0.1" value="${s.strength}" data-lid="${id}" aria-label="Strength of LoRA ${id}"></label>
    <button class="icon sw" data-act="loratoggle" data-lid="${id}" aria-pressed="${on}" aria-label="LoRA ${id}: ${on ? 'on, click to switch off' : 'off, click to switch on'}"
      title="${on ? 'On: click to switch off' : 'Off: click to switch on'}">${on ? 'on' : 'off'}</button>
    <button class="icon" data-act="lorarem" data-lid="${id}" aria-label="Detach LoRA ${id}" title="Detach from the live model">detach</button></div>`;
}

function jobRow(j) {
  const run = j.status === 'running', pct = Math.round((j.progress || 0) * 100);
  const tagc = j.status === 'done' ? 'ok' : run ? 'accent' : j.status === 'error' ? 'modified' : 'ablate';
  return `<div class="job" ${j.run_id != null ? `data-sel="run:${j.run_id}"` : ''}>
    <div class="l1"><span class="tag ${tagc}">${esc(j.status)}</span><span class="rname">${esc(j.tool)}</span>
      ${run ? `<button class="icon" data-act="jobcancel" data-jid="${esc(j.id)}" aria-label="Cancel job ${esc(j.tool)}" title="Cancel this job">cancel</button>`
        : j.run_id != null ? `<button class="link num" data-act="go" data-id="run:${j.run_id}" title="Open the run result">run #${j.run_id}</button>` : ''}</div>
    ${j.desc ? `<div class="l2" title="${esc(j.desc)}">${esc(j.desc)}</div>` : ''}
    <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}" aria-label="${esc(j.tool)} progress"><i style="width:${pct}%"></i></div>
    <div class="l2 num">${pct}%${run && j.eta ? ` · ETA ~${fmtEta(j.eta)} (estimate)` : ''}</div></div>`;
}

function runRow(r) {
  const id = `run:${r.id}`, ok = r.status === 'done', on = picks.includes(r.id);
  return `<div class="row has-chk" data-sel="${id}">
    <input type="checkbox" data-act="pick" data-rid="${r.id}" ${on ? 'checked' : ''} aria-label="Select run ${r.id} for diff">
    <button class="main" data-act="go" data-id="${id}" title="${esc(r.summary)}">
      <span class="l1"><span class="rid num">#${r.id}</span><span class="rname">${esc(r.tool)}</span><span class="tag ${ok ? 'ok' : 'modified'}">${esc(r.status)}</span></span>
      <span class="l2">${r.started ? `<span class="when num">${ago(r.started)}${r.seconds != null ? ` · ${r.seconds < 10 ? r.seconds.toFixed(1) : Math.round(r.seconds)} s` : ''}</span> · ` : ''}${esc(r.summary)}</span></button></div>`;
}

function rsec(key, title, count, body) {
  const isOpen = openLive.has(key);
  return `<section class="sec" data-key="${key}"><h3><button data-act="rsec" data-key="${key}"${key === 'stack' ? ' title="Stack: your list of temporary edits to the model; every tool can run with it"' : ''} aria-expanded="${isOpen}">
    <span class="chev" aria-hidden="true">${isOpen ? '▾' : '▸'}</span><span class="st">${title}</span>${count != null ? `<span class="cnt num">${count}</span>` : ''}</button></h3>
    ${isOpen ? `<div class="sbody">${body}</div>` : ''}</section>`;
}

function renderLive(el) {
  const st = store.state, running = st.jobs.filter(j => j.status === 'running').length, finished = st.jobs.length - running;
  const nl = st.activeLoras.length, nAll = st.stack.length + nl;
  // attached LoRAs change what every tool sees, just like stack edits: they are listed (and detachable) inside the Stack
  setHtml(el.querySelector('.live-icons'),
    `<button class="ico" data-act="rico" data-key="stack" title="Stack: ${st.stack.length} edit(s)${nl ? `, ${nl} LoRA(s) attached` : ''}"><b>Stack</b><span class="num">${nAll}</span></button>
     <button class="ico" data-act="rico" data-key="jobs" title="Jobs: ${running} running, ${st.jobs.length} total"><b>Jobs</b><span class="num">${running}</span></button>`);
  const loraPart = nl ? `<p class="empty">attached LoRAs (every tool sees them)</p>${st.activeLoras.map(loraRow).join('')}` : '';
  const typing = el.contains(document.activeElement) && document.activeElement.classList.contains('lora-str') ? document.activeElement : null;
  const draft = typing && {lid: typing.dataset.lid, value: typing.value, live: typing.defaultValue};
  setHtml(el.querySelector('.live-body'),
    rsec('stack', 'Stack', nAll, (st.stack.length ? st.stack.map(stackRow).join('') + '<button class="clear" data-act="stackclear">clear stack</button>'
      : `<p class="empty">no edits${nl ? '' : ' — every tool sees the plain model'}</p>`) + loraPart) +
    rsec('model', 'Model', null, modelBody(st.model)) +
    rsec('jobs', 'Jobs', running ? `${running} running` : st.jobs.length,
      (st.jobs.length ? st.jobs.map(jobRow).join('') : '<p class="empty">no jobs</p>') + (finished ? '<button class="clear" data-act="jobsclear">clear finished</button>' : '')));
  if (draft && !typing.isConnected) {                       // a redraw (job progress) must not eat a half-typed strength
    const now = el.querySelector(`.lora-str[data-lid="${draft.lid}"]`);
    if (now) { if (draft.value !== draft.live) now.value = draft.value; now.focus(); }
  }
}
// The status poll fires every second or so; rewriting unchanged HTML replaced the buttons under the pointer, so a click whose
// mousedown and mouseup straddled a redraw was lost (Stack × / on-off often needed several tries). Only write real changes.
function setHtml(node, html) { if (node && node.__html !== html) { node.innerHTML = html; node.__html = html; } }

let histQ = '';
function renderHistory(btn, pop) {
  const st = store.state, running = st.jobs.filter(j => j.status === 'running').length;
  picks = picks.filter(id => st.runs.some(r => r.id === id));
  btn.innerHTML = `History <span class="num">${st.runs.length}</span>${running ? `<span class="hist-run num" title="${running} running job(s)">${running}</span>` : ''}`;
  const q = histQ.trim().toLowerCase(), list = q ? st.runs.filter(r => `${r.tool} ${r.status} ${r.summary}`.toLowerCase().includes(q)) : st.runs;
  let box = pop.querySelector('.hist-list');
  if (!box) {                                              // the filter box is built once, so typing in it is never interrupted by a re-render
    pop.innerHTML = '<div class="hist-head"><input type="search" class="hist-q" placeholder="filter runs (tool, status, text)…" aria-label="Filter runs"></div><div class="hist-list"></div>';
    pop.querySelector('.hist-q').addEventListener('input', e => { histQ = e.target.value; renderHistory(btn, pop); });
    box = pop.querySelector('.hist-list');
  }
  box.innerHTML = (picks.length === 2 ? `<button class="diffbtn" data-act="diff">diff #${Math.min(...picks)} vs #${Math.max(...picks)}</button>` : '')
    + (list.length ? list.map(runRow).join('') : `<p class="empty">${st.runs.length ? 'no run matches the filter' : 'no runs yet'}</p>`);
}

// ---------------------------------------------------------------- actions (only reached from user clicks)
async function loraApply(inputs) {
  const r = await post('/api/run/lora_apply', inputs);
  if (r?.error) throw new Error(r.error);
}

async function guarded(fn, okMsg) {
  try { await fn(); if (okMsg) toast(okMsg, 'ok'); } catch (e) { toast(e.message, 'error'); }
  await poll();
}

const actions = {
  ...fileActions,
  go: d => store.select(d.id),
  eye: d => store.toggleShown(+d.aid),
  ivtoggle: d => guarded(() => toggleEdit(+d.iid)),
  async ivremove(d) {
    const iv = store.state.stack.find(i => i.id === +d.iid);
    if (await confirmDialog('Remove stack edit?', `#${d.iid} ${iv?.label || iv?.kind || ''} will be removed from the stack.`, 'Remove')) guarded(() => removeEdit(+d.iid), `Edit ${d.iid} removed`);
  },
  async stackclear() {
    const n = store.state.stack.length;
    if (await confirmDialog('Clear the whole stack?', `All ${n} edit(s) will be removed; every tool will see the plain model.`, 'Clear stack')) guarded(() => del('/api/stack'), 'Stack cleared');
  },
  loratoggle: d => guarded(async () => {
    const on = store.state.loraState.find(x => x.id === +d.lid)?.enabled ?? true;
    await loraApply({action: on ? 'disable' : 'enable', lora: +d.lid});
  }),
  lorarem: d => guarded(async () => {
    const r = await post('/api/run/lora_apply', {action: 'remove', lora: +d.lid});
    if (r?.error) throw new Error(r.error);
  }, `LoRA ${d.lid} detached`),
  async jobcancel(d) {
    if (await confirmDialog('Cancel this job?', 'Partial results are not saved.', 'Cancel job')) guarded(() => cancelJob(d.jid), 'Cancel requested');
  },
  jobsclear: () => guarded(() => del('/api/jobs')),
  diff: () => store.select(`diff:${Math.min(...picks)}:${Math.max(...picks)}`),
};

function toggleSec(set, key, force) {
  (force ?? !set.has(key)) ? set.add(key) : set.delete(key);
}

/** Collapsed-rail icon: open that section, expand the rail through the shell's own toggle, scroll to it. */
function expand(side, el, set, key, render) {
  toggleSec(set, key, true);
  if ($('app').classList.contains(`${side}-collapsed`)) $(`toggle-${side}`).click();
  render();
  el.querySelector(`.sec[data-key="${key}"]`)?.scrollIntoView({block: 'start'});
}

export function initPanels(liveEl, libEl) {
  liveEl.classList.add('panel-live');
  libEl.classList.add('panel-lib');
  libEl.innerHTML = `<div class="lib-icons" aria-label="Library sections"></div>
    <div class="lib-head"><input type="search" id="lib-filter" placeholder="filter library…" aria-label="Filter library"></div><div class="lib-body"></div>`;
  liveEl.innerHTML = '<div class="live-icons" aria-label="Live state summary"></div><div class="live-body"></div>';
  const histBtn = $('btn-history'), pop = $('history-pop');
  let scrollNext = false;

  const lib = () => renderLib(libEl);
  const live = () => renderLive(liveEl);
  const hist = () => renderHistory(histBtn, pop);

  libEl.querySelector('#lib-filter').addEventListener('input', e => { filter = e.target.value.trim().toLowerCase(); lib(); });

  const setHist = (open, refocus = true) => {
    if (pop.hidden !== open) return;
    pop.hidden = !open;
    histBtn.setAttribute('aria-expanded', String(open));
    if (open) { hist(); (pop.querySelector('.hist-q') || pop).focus(); } else if (refocus) histBtn.focus();
  };
  histBtn.onclick = () => setHist(pop.hidden);
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !pop.hidden) setHist(false); });
  document.addEventListener('pointerdown', e => { if (!pop.hidden && !pop.contains(e.target) && !histBtn.contains(e.target)) setHist(false, false); });

  const click = e => {
    const t = e.target.closest('[data-act]');
    if (!t) return;
    const a = t.dataset.act;
    if (a === 'sec') { toggleSec(openLib, t.dataset.key); lib(); }
    else if (a === 'rsec') { toggleSec(openLive, t.dataset.key); live(); }
    else if (a === 'ico') expand('right', libEl, openLib, t.dataset.key, lib);
    else if (a === 'rico') expand('left', liveEl, openLive, t.dataset.key, live);
    else if (actions[a]) actions[a](t.dataset);
  };
  [liveEl, libEl, pop].forEach(el => el.addEventListener('click', click));
  liveEl.addEventListener('change', e => {
    if (!e.target.classList.contains('lora-str')) return;
    const x = e.target.value.trim() === '' ? NaN : +e.target.value;
    if (!Number.isFinite(x)) { toast('strength must be a number', 'error'); e.target.value = e.target.defaultValue; return; }
    guarded(() => loraApply({action: 'strength', lora: +e.target.dataset.lid, strength: x}));
  });
  pop.addEventListener('change', e => {
    if (e.target.dataset.act !== 'pick') return;
    const id = +e.target.dataset.rid;
    picks = e.target.checked ? [...picks.filter(p => p !== id), id].slice(-2) : picks.filter(p => p !== id);
    hist();
    pop.querySelector(`input[data-rid="${id}"]`)?.focus();
  });

  const mark = () => {
    const sel = store.state.selection;
    let target = null;
    for (const el of [liveEl, libEl, pop]) for (const n of el.querySelectorAll('[data-sel]')) {
      const on = !!sel && n.dataset.sel === sel;
      n.classList.toggle('sel', on);
      if (on && el !== pop) target = n;
    }
    if (target && scrollNext) target.scrollIntoView({block: 'nearest'});
    scrollNext = false;
  };
  const withMark = fn => () => { const s = liveEl.scrollTop, r = libEl.scrollTop, h = pop.scrollTop; fn(); liveEl.scrollTop = s; libEl.scrollTop = r; pop.scrollTop = h; mark(); };

  ['artifacts', 'tools', 'shown', 'overlays'].forEach(ev => store.on(ev, withMark(lib)));
  ['stack', 'activeLoras', 'jobs', 'model', 'paused'].forEach(ev => store.on(ev, withMark(live)));
  let kind = modelKind();                          // another kind of model: other tools fit
  store.on('model', () => { if (modelKind() !== kind) { kind = modelKind(); withMark(lib)(); } });
  store.on('structure', () => { withMark(live)(); withMark(lib)(); });           // unit names on Stack items and UNet VAE rows come from the structure
  ['runs', 'jobs'].forEach(ev => store.on(ev, withMark(hist)));
  store.on('selection', sel => {
    const m = /^art:(\d+)$/.exec(sel || '');
    if (m) {   // make sure the section holding the selected artifact is open
      const a = Object.values(store.state.artifacts).flat().find(x => x.id === +m[1]);
      if (a && !openLib.has(a.type)) { openLib.add(a.type); lib(); }
    } else if (sel?.startsWith('tool:') && !openLib.has('tools')) { openLib.add('tools'); lib(); }
    scrollNext = true; mark();
  });
  store.on('layout', mark);   // collapsing is pure CSS; just keep the selection marks in sync

  const refreshDatasets = () => loadDatasets().then(d => { datasets = d; withMark(lib)(); }).catch(() => {});
  store.on('artifacts', refreshDatasets);
  store.on('runs', refreshDatasets);
  lib(); live(); hist(); mark(); refreshDatasets();
  initFileLib(libEl, withMark(lib));
}
