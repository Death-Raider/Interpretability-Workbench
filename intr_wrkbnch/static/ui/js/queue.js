// Run queue: collect tool runs ("Add to queue" in any tool form), then run them one after another from the top-bar Queue button.
// Compatible make_direction items (same inputs except the layer) are merged into ONE run so the model is only run once over the data.
import {runTool} from './api.js';
import {poll, store} from './store.js';
import {esc, toast} from './ui.js';

const KEY = 'wb.ui.queue';
let items = []; try { items = JSON.parse(localStorage.getItem(KEY) || '[]'); } catch { items = []; }
let running = false, stopFlag = false, btn = null, pop = null;
const save = () => { localStorage.setItem(KEY, JSON.stringify(items)); paint(); store.emit('queue', items); };
export const pendingItems = () => items.filter(i => i.state === 'waiting' || i.state === 'running');   // the scene outlines what these will touch
const short = o => Object.entries(o).filter(([k, v]) => v !== '' && v !== false && !['pasted'].includes(k)).slice(0, 6).map(([k, v]) => `${k}=${String(v).slice(0, 18)}`).join(' ');

export function addToQueue(tool, inputs) {
  items.push({id: Date.now() + Math.random(), tool, inputs: {...inputs}, state: 'waiting'}); save();
  toast(`queued: ${tool} (${items.filter(i => i.state === 'waiting').length} waiting)`);
}

/** Merge waiting make_direction items that differ only in layer into one multi-layer run. */
function plan() {
  const out = [], seen = new Map();
  for (const it of items.filter(i => i.state === 'waiting')) {
    if (it.tool === 'make_direction') {
      const {layer, more_layers, name, ...rest} = it.inputs, key = JSON.stringify(rest), g = seen.get(key);
      const ls = [layer, ...String(more_layers || '').split(',').filter(Boolean)].filter(x => x !== undefined && x !== '');
      if (g) { g.layers.push(...ls); g.members.push(it); continue; }
      const entry = {tool: it.tool, base: it.inputs, layers: [...ls], members: [it]}; seen.set(key, entry); out.push(entry);
    } else if (it.tool === 'train_transcoder' && !it.inputs.name && !(it.inputs.out_layer >= 0)) {     // same settings, other layer: one run, activations collected once
      const {layer = 14, more_layers, name, ...rest} = it.inputs, key = 'tc' + JSON.stringify(rest), g = seen.get(key);
      const ls = [layer, ...String(more_layers || '').split(',').filter(Boolean)].map(String);
      if (g) { g.base = {...g.base, more_layers: [...new Set([...g.layers, ...ls])].slice(1).join(',')}; g.layers.push(...ls); g.members.push(it); continue; }
      const entry = {tool: it.tool, base: {...it.inputs}, layers: ls, members: [it]}; seen.set(key, entry); out.push(entry);
    } else if (it.tool === 'train_moe') {                       // queued router / expert trainings with the same settings become ONE joint run
      const {targets, name, ...rest} = it.inputs, key = 'moe' + JSON.stringify(rest), g = seen.get(key);
      if (g) { g.base = {...g.base, targets: `${g.base.targets}; ${targets}`}; g.members.push(it); continue; }
      const entry = {tool: it.tool, base: {...it.inputs}, members: [it]}; seen.set(key, entry); out.push(entry);
    } else out.push({tool: it.tool, base: it.inputs, members: [it]});
  }
  return out.map(e => {
    if (e.tool !== 'make_direction' || e.members.length === 1) return {tool: e.tool, inputs: e.base, members: e.members};
    const ls = [...new Set(e.layers.map(String))];
    return {tool: e.tool, inputs: {...e.base, layer: +ls[0], more_layers: ls.slice(1).join(',')}, members: e.members, merged: ls.length};
  });
}

async function runAll() {
  if (running) return; running = true; stopFlag = false; paint();
  try {
    for (const step of plan()) {
      if (stopFlag) break;
      step.members.forEach(m => { m.state = 'running'; }); save();
      try { await runTool(step.tool, step.inputs); step.members.forEach(m => { m.state = 'done'; }); }
      catch (e) { step.members.forEach(m => { m.state = 'failed'; m.err = e.message; }); toast(`${step.tool} failed: ${e.message}`, 'err'); save(); break; }
      save(); poll();
    }
  } finally { running = false; paint(); }
  toast(stopFlag ? 'queue stopped' : 'queue finished');
}

function paint() {
  if (btn) btn.textContent = `Queue (${items.filter(i => i.state === 'waiting').length})`;
  if (!pop || pop.hidden) return;
  const p = plan(), merged = [...p.filter(s => s.merged).map(s => `${s.merged} make_direction layers merged into one run`), ...p.filter(s => s.tool === 'train_transcoder' && s.members.length > 1).map(s => `${s.members.length} transcoders: activations collected once, then trained one by one`), ...p.filter(s => s.tool === 'train_moe' && s.members.length > 1).map(s => `${s.members.length} MoE trainings run jointly: ${s.inputs.targets}`)].join('; ');
  pop.innerHTML = `<div class="q-h"><b>Run queue</b> <span class="faint">items run one after another; compatible direction builds, transcoders and MoE trainings are merged</span></div>
    <ul>${items.map((i, n) => `<li class="q-${i.state}"><span><b>${esc(i.tool)}</b> ${esc(short(i.inputs))}</span> <em>${i.state}${i.err ? ': ' + esc(i.err) : ''}</em> <button type="button" data-rm="${n}" ${i.state === 'running' ? 'disabled' : ''}>×</button></li>`).join('') || '<li class="faint">empty: use "Add to queue" next to Run in any tool form</li>'}</ul>
    ${merged ? `<p class="faint">${esc(merged)}</p>` : ''}
    <div class="q-b"><button type="button" class="primary" data-q="run" ${running || !p.length ? 'disabled' : ''}>Run queue</button> <button type="button" data-q="stop" ${running ? '' : 'disabled'}>Stop after current</button> <button type="button" data-q="clear">Clear finished</button> <button type="button" data-q="all">Clear all</button></div>`;
  pop.querySelectorAll('[data-rm]').forEach(b => b.onclick = () => { items.splice(+b.dataset.rm, 1); save(); });
  pop.querySelector('[data-q=run]').onclick = runAll;
  pop.querySelector('[data-q=stop]').onclick = () => { stopFlag = true; };
  pop.querySelector('[data-q=clear]').onclick = () => { items = items.filter(i => i.state === 'waiting' || i.state === 'running'); save(); };
  pop.querySelector('[data-q=all]').onclick = () => { if (!running) { items = []; save(); } };
}

export function initQueue() {
  btn = document.getElementById('btn-queue'); if (!btn) return;
  pop = document.createElement('div'); pop.id = 'queue-pop'; pop.hidden = true; document.body.append(pop);
  btn.onclick = () => { pop.hidden = !pop.hidden; paint(); };
  // the server job carries on after a reload, so never queue it a second time
  items.forEach(i => { if (i.state === 'running') { i.state = 'failed'; i.err = 'page reloaded while this ran: check the run log before queueing it again'; } });
  paint();
}
