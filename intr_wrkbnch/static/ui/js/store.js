// Single source of truth for the 3D UI + a tiny event bus (UI_SPEC.md "Data contract").
// Views never keep their own copy of server state: they read store.state and re-render on events.
import {api, runTool} from './api.js';
import {toast} from './ui.js';
import {prepareFile} from './modelfile.js';

const listeners = {};
export const OVERLAY_TYPES = ['trajectory', 'rotation'];       // artifact types drawn above the model, controlled by the overlay list
const OVER_KEY = 'wb.ui.overlays';
function loadOverlays() {                  // the "Above the model" list survives a reload (entries whose run / artifact is gone are dropped once the lists are known)
  try { const j = JSON.parse(localStorage.getItem(OVER_KEY) || '[]'); return Array.isArray(j) ? j.filter(o => o && (o.kind === 'run' || o.kind === 'art') && Number.isFinite(+o.id)).map(o => ({...o, id: +o.id})) : []; }
  catch { return []; }
}
export const store = {
  state: {
    model: null, structure: null, stack: [], activeLoras: [], loraState: [], artifacts: {}, tools: {}, help: {tools: {}, guide: '', lessons: []},
    jobs: [], runs: [], selection: null, view: {level: 'layer', first: 0, span: 4}, shown: new Set(), paused: [],
    overlays: loadOverlays(),            // drawn above the model: [{kind: 'run' | 'art', id, hidden, view?}] (runs: trajectories / logit lens; art: saved trajectory sets, rotations)
    moe: {prompt: 'The capital of France is', tok: -1, data: null},   // mixture-of-experts routing view: prompt, chosen token, last /moe_routing result (shared by the scene and the router's inspector)
    rotSel: null,            // {id, layer}: the rotation tile picked in the scene (the inspector shows its detail)
  },
  on(evt, fn) { (listeners[evt] ??= []).push(fn); return () => listeners[evt] = listeners[evt].filter(f => f !== fn); },
  emit(evt, payload) { (listeners[evt] || []).forEach(fn => { try { fn(payload, store.state); } catch (e) { console.error(evt, e); } }); },
  set(key, value) { store.state[key] = value; store.emit(key, value); },
  select(id) { store.state.selection = id; store.emit('selection', id); },
  toggleShown(artId) {
    if (OVERLAY_TYPES.includes(store.artType(artId))) return store.overlayEye('art', artId);     // trajectory sets / rotations are overlays
    const s = store.state.shown; s.has(artId) ? s.delete(artId) : s.add(artId);
    store.emit('shown', s);
  },
  artType: id => Object.values(store.state.artifacts || {}).flat().find(a => a.id === id)?.type,
  isShown: a => OVERLAY_TYPES.includes(a.type) ? !!store.overlayOf('art', a.id) && !store.overlayOf('art', a.id).hidden : store.state.shown.has(a.id),
  // ---- overlays (lines / tiles drawn above the model; the scene's "Above the model" list is the control for them)
  overlayOf: (kind, id) => store.state.overlays.find(o => o.kind === kind && o.id === +id),
  overlayAdd(kind, id, extra = {}) {
    const o = store.overlayOf(kind, id);
    if (o) o.hidden = false; else store.state.overlays.push({kind, id: +id, hidden: false, ...extra});
    store.emit('overlays', store.state.overlays);
  },
  overlayRemove(kind, id) { store.state.overlays = store.state.overlays.filter(o => !(o.kind === kind && o.id === +id)); store.emit('overlays', store.state.overlays); },
  overlayEye(kind, id) { const o = store.overlayOf(kind, id); if (!o) return store.overlayAdd(kind, id); o.hidden = !o.hidden; store.emit('overlays', store.state.overlays); },
  /** Toggle presence (inspector "Show / Hide in 3D view"). */
  overlayToggle(kind, id) { store.overlayOf(kind, id) ? store.overlayRemove(kind, id) : store.overlayAdd(kind, id); },
  /** Copy the drawn data of runs into a saved 'trajectory' artifact; its overlay replaces those runs' overlays. Resolves with the artifact id. */
  async saveTrajectorySet(runIds, name = '') {
    const res = await runTool('save_trajectories', {run_ids: runIds.join(','), name});
    const aid = res.artifacts?.[0];
    await loadArtifacts();
    if (aid != null) { runIds.forEach(r => { store.state.overlays = store.state.overlays.filter(o => !(o.kind === 'run' && o.id === +r)); }); store.overlayAdd('art', aid); }
    toast(`Saved trajectory set #${aid}: it now survives run-log cleanup (library > Trajectories)`, 'ok');
    return aid;
  },
};

store.on('overlays', ov => { try { localStorage.setItem(OVER_KEY, JSON.stringify(ov)); } catch { /* private mode / quota: not critical */ } });

/** Parse a shared object id into its parts: 'mod:10:self_attn.q_proj' -> {kind:'mod', layer:10, path:'self_attn.q_proj'} */
// ---- the parts of a decoder layer / vision block as the scene draws them
export const PLE = 'per_layer_input';                       // the abstract box standing for Gemma's per-layer-embedding modules (not a real module)
/** Top-level modules in execution order, with the run per_layer_input_gate .. post_per_layer_input_norm folded into one 'group' module (its real parts = children). */
export function layerItems(mods = []) {
  const a = mods.findIndex(m => /^per_layer_/.test(m.name));
  if (a < 0) return mods;
  let b = a; mods.forEach((m, i) => { if (/per_layer/.test(m.name)) b = i; });
  if (b === a) return mods;
  return [...mods.slice(0, a), {name: PLE, kind: 'group', type: 'per-layer input (grouped)', params: {}, children: mods.slice(a, b + 1)}, ...mods.slice(b + 1)];
}
/** Indices (into items) after which a residual "+" sits: the server's adds_after names, else derived from the module names. */
export function addPoints(items, addsAfter) {
  const names = items.flatMap(m => m.kind === 'group' ? m.children.map(c => c.name) : [m.name]);
  const adds = Array.isArray(addsAfter) ? addsAfter
    : names.some(n => n === 'pre_feedforward_layernorm' || n === 'post_feedforward_layernorm')
      ? ['post_attention_layernorm', 'post_feedforward_layernorm', 'post_per_layer_input_norm']
      : items.filter(m => m.kind === 'attn' || m.kind === 'mlp').map(m => m.name);
  return new Set(adds.map(n => items.findIndex(m => m.name === n || (m.kind === 'group' && m.children.some(c => c.name === n)))).filter(i => i >= 0));
}
export const weightKey = n => Object.keys(n?.params || {}).find(k => k === 'weight' || k === 'linear.weight');   // the weight's name below a module: a wrapped projection keeps it one level down
export const normName = n => ({input_layernorm: 'input norm', post_attention_layernorm: 'post-attn norm', pre_feedforward_layernorm: 'pre-mlp norm', post_feedforward_layernorm: 'post-mlp norm',
  layer_norm1: 'norm 1', layer_norm2: 'norm 2'})[n] ?? n.replace('layer_norm', 'norm ');

export function parseId(id) {
  if (!id) return null;
  const [kind, a, ...rest] = String(id).split(':');
  if (kind === 'mod') return {kind, layer: +a, path: rest.join(':')};
  if (kind === 'resid') return {kind, layer: +a};
  if (kind === 'part') return {kind, part: a, i: rest.length ? +rest[0] : null, mod: rest.slice(1).join(':') || null};     // 'part:text', 'part:vae:3' (js/parts.js)
  if (kind === 'vis') return {kind, vl: +a, path: rest.join(':')};      // vision-encoder block (VLMs): 'vis:5' or 'vis:5:self_attn.q_proj'; 'vproj' = the projector
  if (['iv', 'art', 'run'].includes(kind)) return {kind, id: +a};
  if (kind === 'tool') return {kind, name: a};
  return {kind};
}

/** Where a stack edit sits, as a short label: "L5" (language-model layer), "V5" (vision block), "proj" (the projector). Text-only models always get "L<n>". */
export const modelKind = () => store.state.model?.kind || (store.state.model?.vlm ? 'vlm' : 'lm');
/** Which side's form fields apply (a schema field's "on"): 'lm', 'picture' (image UNet, image transformer) or neither. */
export const modelSide = () => ({lm: 'lm', vlm: 'lm', unet: 'picture', dit: 'picture'})[modelKind()];
export const otherSide = p => !!p?.on && p.on !== modelSide();
/** Layers (first and last) a trained artifact reads or writes, from its metadata. */
export function artLayers(a) {
  const m = a.meta || {}, l = m.layers;
  if (a.type === 'crosscoder') return (m.sources || []).map(s => +(Array.isArray(s) ? s[0] : typeof s === 'string' ? parseInt(s, 10) : s.layer));
  if (a.type === 'clt') { const ns = Array.isArray(l) ? l.map(Number) : String(l || '').split(/[-,\s]+/).map(Number); return ns.length ? Array.from({length: Math.max(...ns) - Math.min(...ns) + 1}, (_, i) => Math.min(...ns) + i) : []; }
  return [m.layer, m.out_layer].filter(x => x != null && +x >= 0).map(Number);
}
/** 'D0.0, M.0': where a UNet's trained block sits (its units are named, and the UNet view lists it here instead of drawing it). */
export const unitsText = a => a.model === store.state.model?.source && modelKind() === 'unet' ? [...new Set(artLayers(a))].map(l => unitOf(l)?.label ?? `unit ${l}`).join(', ') : '';
/** The next or previous layer on the same grid (a UNet unit: same resolution and width), as [first, second]; null = none. */
function neighbours(L) {
  const ls = store.state.structure?.layers || [], same = (a, b) => ls[a] && ls[b] && (!ls[a].unit || ['res', 'ch_out'].every(k => ls[a].unit[k] === ls[b].unit?.[k]));
  return same(L, L + 1) ? [L, L + 1] : same(L - 1, L) ? [L - 1, L] : null;
}
/** On an image model: the dataset a block was trained on, for the tools that measure its features. */
export const trainedOn = a => modelSide() === 'picture' && a.meta?.dataset ? {dataset: a.meta.dataset} : {};
/** Training a block at (L, site), and the tools of the blocks already trained there. `group` = the fold the button goes into. */
function coderActions(L, site) {
  const unet = modelKind() === 'unet', src = store.state.model.source, mine = type => (store.state.artifacts?.[type] || []).filter(a => a.model === src && artLayers(a).includes(L)).sort((a, b) => b.id - a.id);
  const vaeSite = unet ? 'block_out' : ['resid_post', 'attn_out', 'mlp_out'].includes(site) ? site : null, near = neighbours(L);
  const train = (tool, inputs) => ({tool, group: 'Train a block here', inputs}), use = (tool, inputs, label) => ({tool, group: 'Trained blocks here', inputs, label});
  const stack = (label, inputs) => ({tool: 'stack_add', label, inputs: {steps: '', ...inputs}});
  const [tc] = mine('transcoder'), [cc] = mine('crosscoder'), [clt] = mine('clt'), [vae] = mine('vae'), [sae] = mine('sae');
  const onePoint = vae && (!vae.meta.out_site || ['same', vae.meta.in_site].includes(vae.meta.out_site)) && !(vae.meta.out_layer >= 0 && vae.meta.out_layer != vae.meta.layer);
  return [train('train_transcoder', {layer: L}), ...(vaeSite ? [train('train_vae', {layer: L, in_site: vaeSite, out_site: 'same'}), train('vae_size_sweep', {layer: L, in_site: vaeSite, out_site: 'same'})] : []),
    ...(near ? [train('train_crosscoder', {sources: near.map(l => `${l} ${unet ? 'block_out' : 'resid_post'} base`).join('\n')}), train('train_clt', {layers: near.join('-')})] : []),
    ...(sae ? [use('sae_feature_report', {sae: sae.id, ...trainedOn(sae)})] : []),
    ...(tc ? [use('transcoder_features', {transcoder: tc.id, ...trainedOn(tc)}), stack(`Stack: replace with transcoder #${tc.id}`, {kind: 'tc_replace', transcoder: tc.id})] : []),
    ...(cc ? [use('crosscoder_features', {crosscoder: cc.id})] : []),
    ...(clt ? [use('clt_features', {clt: clt.id}), use('clt_feature_report', {clt: clt.id, layer: L, ...trainedOn(clt)}), stack(`Stack: replace with CLT #${clt.id}`, {kind: 'clt_replace', clt: clt.id}),
      stack(`Stack: clamp a feature of CLT #${clt.id}`, {kind: 'clt_clamp', clt: clt.id, layers: String(L)})] : []),
    ...(vae ? [use('stack_vae', {vae: vae.id}), use('vae_trajectory', {vae: vae.id}), ...(onePoint ? [use('vae_steer', {vae: vae.id}), use('latent_map', {vae: vae.id})] : []),
      use('compare_coders', {vae: vae.id, sae: 0, transcoder: 0})] : [])];
}
/** The tools that work at one point (layer, site) of a picture model, as inspector actions. The ones of a trained artifact once one exists at that layer. */
export function pointActions(L, site) {
  if (modelSide() !== 'picture' || store.state.model?.video) return [];
  const dirSite = {block_in: 'resid_pre', block_out: 'resid_post', res_out: 'mlp_out', resid_post: 'resid_post', attn_out: 'attn_out', mlp_out: 'mlp_out'}[site];
  const saes = (store.state.artifacts?.sae || []).filter(a => a.model === store.state.model.source && +a.meta?.layer === L).sort((a, b) => b.id - a.id);
  const sae = saes.find(a => a.meta.site === site) || saes[0];
  return [{tool: 'collect_activations', inputs: {layer: L, site}},
    ...(dirSite ? [{tool: 'make_direction', inputs: {layer: L, site: dirSite}}, {tool: 'steer_sweep', inputs: {layers: String(L)}}, {tool: 'steer_curve', inputs: {layers: String(L)}}] : []),
    ...(sae ? [{tool: 'feature_browser', inputs: {sae: sae.id, acts: sae.meta.acts_artifact}}, {tool: 'feature_search', inputs: {sae: sae.id}},
      {tool: 'stack_add', label: `Stack: clamp a feature of SAE #${sae.id}`, inputs: {kind: 'sae_clamp', sae: sae.id, layers: String(L), site: sae.meta.site, steps: ''}}] : []),
    ...coderActions(L, site), ...circuitActions(L, site), ...weightActions(L)];
}
/** The weight tools and the rotation of one layer of a picture model; landscapes only on a UNet (a compressed transformer's weights are never written). */
function weightActions(L) {
  const layers = String(L), act = (tool, inputs, note) => ({tool, group: 'Weights and comparison', inputs, note});
  return [...(modelKind() === 'unet' ? [act('perturb_landscape', {layers})] : []), act('weight_direction', {layers}), act('weight_compare', {layers, detail_layer: L}),
    act('fit_rotation', {layers}, 'model_a = base and model_b = current compare the model without and with the Stack: with an empty Stack the two are the same.')];
}
/** The circuit tools and views at (L, site) of a picture model, with the layer filled in; only those that can work there. */
function circuitActions(L, site) {
  const unet = modelKind() === 'unet', text = !unet || !!store.state.model.text, sites = unitOf(L)?.sites || [], src = store.state.model.source;
  const attn = unet ? sites.includes('attn_out') && !['res_out', 'cross_out', 'ff_out'].includes(site) : !['mlp_out', 'cross_out'].includes(site);
  const neurons = unet && sites.includes('res_out') && !['attn_out', 'cross_out', 'ff_out'].includes(site);     // gradients: UNets only
  const layers = String(L), act = (tool, inputs) => ({tool, group: 'Circuits and views', inputs});
  const analysis = text ? 'activation_patching' : attn ? 'head_ablation_scan' : neurons ? 'neuron_attribution' : null;
  const mine = type => (store.state.artifacts?.[type] || []).filter(a => a.model === src).sort((a, b) => b.id - a.id);
  const at = a => artLayers(a)[0], dicts = [...mine('sae'), ...mine('transcoder')], here = dicts.filter(a => at(a) === L);
  const later = here.length && dicts.find(a => at(a) > L), earlier = here.length && dicts.find(a => at(a) < L);
  const pair = later ? [here[0], later] : earlier ? [earlier, here[0]] : null;
  const clt = mine('clt').find(a => artLayers(a).length > 1 && artLayers(a).includes(L)), cl = clt && artLayers(clt);
  const graph = mine('graph').find(a => a.meta?.picture && [a.meta.src_layer, a.meta.dst_layer].includes(L));
  return [...(text ? [act('activation_patching', {layers, site})] : []), ...(text && unet ? [act('attribution_patching', {layers, site})] : []),
    ...(attn ? [act('attention', {layer: L}), act('head_ablation_scan', {layers}), act('stack_head_curve', {layer: L})] : []),
    ...(neurons ? [act('neuron_attribution', {layers})] : []),
    act('circuit_graph', {min_layer: L}), ...(analysis ? [act('circuit_diff', {layers, analysis, ...(text ? {site} : {})})] : []),
    ...(pair ? [act('feature_graph', {src_sae: pair[0].id, dst_sae: pair[1].id})] : []),
    ...(clt ? [act('clt_graph', {clt: clt.id, src_layer: L < cl.at(-1) ? L : cl[0], dst_layer: cl.at(-1)})] : []),
    ...(graph ? [act('graph_edit', {graph: graph.id})] : []),
    act('layer_stats', {}), act('activation_pca_3d', {layers}), act('layer_trajectory_3d', {along: 'steps', layer: L})];
}
/** Does this tool work on the loaded kind of model? ('lm' covers text and vision-language models) */
export const kindOk = t => (!t?.kinds || t.kinds.includes(['unet', 'file', 'image_vae', 'dit'].includes(modelKind()) ? modelKind() : 'lm'))
  && !(t?.text && modelKind() === 'unet' && !store.state.model?.text)      // the prompt tools: text-guided UNets only
  && !(store.state.model?.video && t?.schema?.properties?.seed?.on === 'picture')       // made through pictures: not for video models
  && (t?.video == null || modelKind() !== 'dit' || t.video === !!store.state.model?.video);     // dit: some tools are for videos or for pictures only
/** The "layers" are named units (image UNet, image VAE). */
export const hasUnits = s => ['unet', 'image_vae'].includes(s?.kind);
/** A text-to-image transformer: drawn like a text model, but nothing in it reads or writes words. */
export const isDit = s => (s?.kind ?? s?.model?.kind) === 'dit';
export const unitOf = i => store.state.structure?.layers?.[i]?.unit;
/** [0,1,2,5] -> '0-2,5' */
export function stepsText(steps) {
  const out = [];
  for (const s of [...[].concat(steps ?? [])].sort((a, b) => a - b)) { const r = out.at(-1); if (r && s === r[1] + 1) r[1] = s; else out.push([s, s]); }
  return out.map(([a, b]) => a === b ? `${a}` : `${a}-${b}`).join(',');
}
export const stackSite = iv => iv.kind === 'expert_scale' && iv.params?.expert != null ? `expert ${iv.params.expert}` : iv.site;
export function stackWhere(iv) {
  if (iv.part) return `${iv.part === 'text' ? 'T' : 'VAE '}${[].concat(iv.layer).join(',')}`;       // layer numbers count inside a part
  if (hasUnits(store.state.structure)) {                                     // a UNet's "layers" are named units: D1.0, M.0, U3.2
    const m = /^model\.layers\.(\d+)\./.exec(iv.params?.module || iv.params?.param || '');
    return (m ? [+m[1]] : [].concat(iv.layer ?? [])).map(i => unitOf(i)?.label ?? `unit ${i}`).join(',');
  }
  const vs = store.state.structure?.vision, site = String(iv.site || ''), lp = vs?.layers_path;
  if (site === 'proj_out') return 'proj';
  if (site.startsWith('vis_')) return `V${[].concat(iv.layer).join(',')}`;
  const pr = String(iv.params?.module || iv.params?.param || '');            // weight edits and weight masks name their tensor's module
  if (vs && pr && (iv.kind === 'weight_edit' || iv.kind === 'weight_mask')) {
    const m = lp && pr.startsWith(lp + '.') ? /^(\d+)\./.exec(pr.slice(lp.length + 1)) : null;
    if (m) return `V${m[1]}`;
    if (vs.projector?.name && pr.startsWith(vs.projector.name)) return 'proj';
  }
  return `L${iv.layer}`;
}

/** Semantic class for a stack edit kind (one colour meaning everywhere, see tokens.css). */
export function editClass(iv) {
  const k = iv.kind;
  if (['add', 'set_proj'].includes(k)) return 'steer';
  const scaled = k === 'scale' || k === 'expert_scale', fs = scaled ? iv.params?.factors : null;      // one factor per unit: any boost or sign flip makes a mixed item "modified"
  if (fs) return fs.some(f => f > 1 || f < 0) ? 'modified' : 'ablate';
  if (['zero', 'ablate_dir', 'ablate_heads'].includes(k) || (scaled && (iv.params?.factor ?? 1) < 1)) return 'ablate';
  if (k === 'sae_edge' || k === 'tc_edge') return (iv.params?.weight ?? 1) === 0 ? 'ablate' : 'modified';
  return 'modified';      // set_dims, patch, sae_clamp, tc_clamp, tc_replace, scale up, anything else that injects values
}

const ARTIFACT_TYPES = ['transcoder', 'clt', 'crosscoder', 'sae', 'vae', 'lora', 'vector', 'acts', 'graph', 'snapshot', 'stack', 'wdir', 'trajectory', 'rotation', 'model', 'moe_patch'];

export async function loadStatic() {
  const [tools, help] = await Promise.all([api('/api/tools'), api('/api/help').catch(() => null)]);
  store.set('tools', Object.fromEntries(tools.map(t => [t.name, t])));
  if (help) store.set('help', help);
}

export async function loadStructure() {
  try { const s = await api('/api/model/structure'); store.set('structure', s.kind === 'file' ? prepareFile(s) : s); }
  catch (e) { store.set('structure', null); console.warn('structure:', e.message); }
}

const SCENE_TYPES = ['transcoder', 'clt', 'sae', 'vae', 'crosscoder', 'graph'];
let knownIds = null;
export async function loadArtifacts() {
  const all = await api('/api/artifacts');
  const by = Object.fromEntries(ARTIFACT_TYPES.map(t => [t, []]));
  for (const a of all) (by[a.type] ??= []).push(a);
  const knownIds0 = knownIds;
  const fresh = knownIds ? all.filter(a => !knownIds.has(a.id) && SCENE_TYPES.includes(a.type)) : [];
  knownIds = new Set(all.map(a => a.id));
  const gone = store.state.overlays.filter(o => o.kind === 'art' && !knownIds.has(o.id));
  if (gone.length) { store.state.overlays = store.state.overlays.filter(o => !gone.includes(o)); store.emit('overlays', store.state.overlays); }
  fresh.forEach(a => store.state.shown.add(a.id));     // a newly built transcoder/SAE/crosscoder/graph appears in the scene by itself
  const freshRot = knownIds0 && !hasUnits(store.state.structure) ? all.filter(a => !knownIds0.has(a.id) && a.type === 'rotation') : [];     // so does a new rotation (a saved trajectory set is drawn by the code that saved it)
  freshRot.forEach(a => store.overlayAdd('art', a.id));
  store.set('artifacts', by);
  if (fresh.length || freshRot.length) store.emit('newArtifacts', [...fresh, ...freshRot]);
}

export async function loadDatasets() {
  return api('/api/choices/datasets');
}

/** One toast per server start saying what came back from the last session. */
function broughtBack(r) {
  if (localStorage.getItem('wb-restored') === String(r.at)) return;
  localStorage.setItem('wb-restored', String(r.at));
  const parts = [r.n && `${r.n} Stack edit${r.n > 1 ? 's' : ''}`, r.image, r.loras && `${r.loras} LoRA${r.loras > 1 ? 's' : ''}`].filter(Boolean);
  const list = parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts.at(-1)}` : parts[0];
  if (list) toast(`Brought back ${list} from last time`, 'ok');
  if (r.skipped.length) toast(`Could not bring back ${r.skipped.length} thing(s): ${r.skipped.join('; ')}`, 'error');
}

let lastModelKey = null;
/** Poll live state (status, jobs, runs). Reloads structure/artifacts when the model or artifact count changes. */
export async function poll() {
  try {
    const s = await api('/api/status');
    const key = s.model.loaded ? `${s.model.source}|${s.model.n_layers}${s.model.kind ? `|${s.model.kind}` : ''}${s.model.part ? `|${s.model.part}` : ''}` : 'none';
    store.set('model', s.model);
    if (s.restored) broughtBack(s.restored);
    if (JSON.stringify(s.stack) !== JSON.stringify(store.state.stack)) store.set('stack', s.stack);
    // on / off / strength changes count as a change of the attached LoRAs: whatever follows 'activeLoras' refreshes
    const ls = s.lora_state || [];
    if (JSON.stringify([s.active_loras, ls]) !== JSON.stringify([store.state.activeLoras, store.state.loraState])) { store.state.loraState = ls; store.set('activeLoras', s.active_loras); }
    if (key !== lastModelKey) { lastModelKey = key; if (s.model.loaded) await loadStructure(); }
    const [jobs, runs] = await Promise.all([api('/api/jobs'), api('/api/runs?limit=40')]);
    if (JSON.stringify(jobs) !== JSON.stringify(store.state.jobs)) {
      const finished = store.state.jobs.some(j => j.status === 'running' && jobs.find(n => n.id === j.id && n.status !== 'running'));
      store.set('jobs', jobs);
      if (finished) await loadArtifacts();          // a finished job may have saved artifacts
    }
    if (JSON.stringify(runs.map(r => r.id + r.status)) !== JSON.stringify(store.state.runs.map(r => r.id + r.status))) store.set('runs', runs);
  } catch (e) { store.emit('offline', e.message); }
}
