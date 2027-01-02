// Rendering helpers for the inspector: markdown, tool-result rendering (text/tables/Plotly), schema-driven tool forms.
// Ported from the classic UI (md, field, collect, render, datalist choices) and restyled to tokens.css.
import {api, runTool} from './api.js';
import {store, poll, modelKind, modelSide, otherSide, unitOf} from './store.js';
import {esc, toast, confirmDialog} from './ui.js';
import {labelPanel} from './label.js';
import {patchSpec, showPatch} from './patchview.js';
import {padResult} from './latentpad.js';

/** Tiny markdown -> html (headings, bold, italics, code, fenced code, lists, tables, paragraphs). */
export function md(src) {
  const inline = t => esc(t).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
                            .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, '$1<i>$2</i>');
  const lines = String(src || '').split('\n'); let out = '', i = 0;
  const isItem = l => /^\s*([-*]|\d+\.)\s+/.test(l);
  while (i < lines.length) {
    const l = lines[i];
    if (l.startsWith('```')) {
      const buf = []; i++;
      while (i < lines.length && !lines[i].startsWith('```')) buf.push(lines[i++]);
      i++; out += `<pre><code>${esc(buf.join('\n'))}</code></pre>`; continue;
    }
    const h = l.match(/^(#{1,4})\s+(.*)/);
    if (h) { const n = Math.min(5, h[1].length + 2); out += `<h${n}>${inline(h[2])}</h${n}>`; i++; continue; }
    if (/^\s*\|/.test(l)) {
      let rows = []; while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(lines[i++]);
      rows = rows.filter(r => !/^\s*\|[\s:|-]+\|\s*$/.test(r)).map(r => r.trim().replace(/^\||\|$/g, '').split('|'));
      out += '<div class="rx-scroll"><table class="rx">' + rows.map((r, k) => '<tr>' + r.map(c => k ? `<td>${inline(c.trim())}</td>` : `<th>${inline(c.trim())}</th>`).join('') + '</tr>').join('') + '</table></div>';
      continue;
    }
    if (isItem(l)) {
      const ol = /^\s*\d+\./.test(l), items = [];
      while (i < lines.length && isItem(lines[i])) items.push(lines[i++].replace(/^\s*([-*]|\d+\.)\s+/, ''));
      out += (ol ? '<ol>' : '<ul>') + items.map(x => `<li>${inline(x)}</li>`).join('') + (ol ? '</ol>' : '</ul>'); continue;
    }
    if (!l.trim()) { i++; continue; }
    const buf = [];
    while (i < lines.length && lines[i].trim() && !/^(#|```|\s*\|)/.test(lines[i]) && !isItem(lines[i])) buf.push(lines[i++]);
    if (!buf.length) buf.push(lines[i++]);
    out += `<p>${inline(buf.join(' '))}</p>`;
  }
  return `<div class="md">${out}</div>`;
}

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Dark layout for a tool's plot: transparent paper, token text colour; the tool's own titles/axes are kept. */
export function darkLayout(layout = {}) {
  const grid = css('--border'), line = css('--border-strong');
  const axis = (a = {}) => ({gridcolor: grid, zerolinecolor: line, linecolor: line, ...a});
  const out = {...layout, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: {color: css('--text'), family: css('--font'), size: 12, ...layout.font},
    hoverlabel: {bgcolor: css('--surface-2'), bordercolor: css('--border-strong'), font: {color: css('--text'), family: css('--mono'), size: 12}, ...layout.hoverlabel},
    xaxis: axis({automargin: true, ...layout.xaxis}), yaxis: axis({automargin: true, ...layout.yaxis})};   // automargin: axis titles never clip
  for (const k of Object.keys(layout)) if (/^[xy]axis\d+$/.test(k)) out[k] = axis({automargin: true, ...layout[k]});
  const xt = layout.xaxis?.title?.text ?? layout.xaxis?.title;
  if (xt && layout.margin && layout.margin.b < 68) out.margin = {...layout.margin, b: 68};            // automargin alone cuts the title in half after the panel is resized
  if (layout.scene) {
    const sc = layout.scene;
    out.scene = {...sc, bgcolor: 'rgba(0,0,0,0)', xaxis: axis(sc.xaxis), yaxis: axis(sc.yaxis), zaxis: axis(sc.zaxis)};
  }
  return out;
}

const cell = c => typeof c === 'number' ? +c.toFixed(4) : c;
// spec = patchSpec() of the table: rows that name a picture + patch get a small "show" box at the start (see patchview.js)
const tableHtml = (t, spec, ti) => `<div class="rx-scroll"><table class="rx"><tr>${spec ? '<th class="rx-showh" title="show the picture with this patch outlined"></th>' : ''}${t.columns.map(c => `<th>${esc(c)}</th>`).join('')}</tr>` +
  t.rows.map((row, i) => `<tr>${spec ? `<td class="rx-showc">${spec.at(row) ? `<button type="button" class="rx-show" data-pt="${ti}" data-pi="${i}" title="Show this picture with the patch outlined">show</button>` : ''}</td>` : ''}${row.map(c => `<td>${esc(cell(c))}</td>`).join('')}</tr>`).join('') + '</table></div>';


const COLORWAY = ['#9fd27a', '#f2a6c8', '#f3c46d', '#7fc8e8', '#c9a7f2', '#ff8c6e', '#6fe0c4', '#e8e2d0'];

/** Per-plot toolbar: expand to a full-screen overlay, and overlay the same plot from another run of the same tool (traces named "#id", dashed). */
function plotTools(div, idx, r) {
  const bar = document.createElement('div'); bar.className = 'rx-ptools';
  bar.innerHTML = '<button type="button" class="px" title="Expand this plot to fill the window (Esc to close)">⤢ expand</button><select class="po" title="Draw the same plot from another run of this tool on top"><option value="">overlay run…</option></select><button type="button" class="pc" hidden title="Remove the overlaid runs">clear overlay</button>';
  div.before(bar); div.dataset.h = div.style.height;
  const mine = (store.state.runs || []).find(x => x.id === r.run_id), tool = r.tool || mine?.tool, sel = bar.querySelector('.po');
  (store.state.runs || []).filter(x => tool && x.tool === tool && x.id !== r.run_id && x.status === 'done').slice(0, 30)
    .forEach(x => sel.append(new Option(`#${x.id} ${String(x.summary || '').slice(0, 40)}`, x.id)));
  if (sel.options.length < 2) sel.hidden = true;
  const base = div.data?.length || 0; let added = 0;
  sel.onchange = async () => {
    const id = sel.value; if (!id) return; sel.value = '';
    try {
      const d = await api(`/api/runs/${id}`), pl = d.result?.plots?.[idx];
      if (!pl) return toast(`run #${id} has no plot ${idx + 1}`, 'err');
      const tr = pl.data.map(t => ({...t, name: `#${id} ${t.name || ''}`.trim(), line: {...(t.line || {}), dash: 'dot'}, showlegend: true, opacity: 0.6, xaxis: undefined, yaxis: undefined, scene: undefined, coloraxis: undefined}))
        .filter(t => !['heatmap', 'surface', 'image'].includes(t.type));
      if (!tr.length) return toast('that plot type cannot be overlaid', 'err');
      await Plotly.addTraces(div, tr); added += tr.length; bar.querySelector('.pc').hidden = false;
      const line = lensLine(d.result?.data, `Run #${esc(id)}: `), first = div.closest('.rx-plot')?.parentElement?.querySelector('.rx-answer');
      if (line && first) first.insertAdjacentHTML('afterend', line);
    } catch (e) { toast(e.message, 'err'); }
  };
  bar.querySelector('.pc').onclick = async () => { if (added) await Plotly.deleteTraces(div, [...Array(added).keys()].map(i => base + i)); added = 0; bar.querySelector('.pc').hidden = true; };
  // the inspector card has a backdrop-filter, which makes it the containing block of position:fixed: the "full" plot was cropped to the card.
  // So while expanded the plot lives on <body>, with a placeholder holding its place in the card.
  let ph = null, below = null;                              // a picture model's own bottom margin comes back with the small view
  const shut = () => {
    div.classList.remove('rx-full'); document.body.classList.remove('rx-fullbody'); document.removeEventListener('keydown', esc_, true);
    if (ph) { if (ph.isConnected) ph.replaceWith(div); else div.remove(); ph = null; }   // the card was redrawn meanwhile: its plot is gone, drop this one
    div.style.height = div.dataset.h || ''; setTimeout(() => { if (!div.isConnected || !div.getClientRects().length) return; Plotly.Plots.resize(div); if (!div._fullLayout?.scene) Plotly.relayout(div, {'margin.b': below}); }, 50);
  };
  const esc_ = e => { if (e.key === 'Escape' && div.classList.contains('rx-full')) { e.stopImmediatePropagation(); e.preventDefault(); shut(); } };   // capture phase: Esc leaves full view only, the window stays
  bar.querySelector('.px').onclick = () => {
    if (div.classList.contains('rx-full')) return shut();
    below = modelSide() === 'picture' ? div.layout?.margin?.b ?? null : null;
    ph = document.createElement('div'); ph.style.height = div.dataset.h || '260px'; div.before(ph); document.body.append(div);
    div.classList.add('rx-full'); document.body.classList.add('rx-fullbody'); document.addEventListener('keydown', esc_, true);
    div.style.height = ''; setTimeout(() => { if (!div.isConnected || !div.getClientRects().length) return; Plotly.Plots.resize(div); if (!div._fullLayout?.scene) Plotly.relayout(div, {'margin.b': 84}); }, 50);   // room for the x-axis title
  };
}

const BAR = 34;                                                            // the height of Plotly's toolbar
/** A strip of pictures as wide as the window: as tall as its pictures are then, with the captions broken into lines that fit. */
function fitStrip(lay, trace, n, width) {
  const png = atob(trace.source.split(',')[1].slice(0, 32)), size = at => [0, 1, 2, 3].reduce((v, i) => v * 256 + png.charCodeAt(at + i), 0);
  const inner = width - 30, room = Math.max(8, Math.floor(inner / n / 6));          // 30: the box's padding and the side margins
  let most = 1;
  lay.annotations = lay.annotations.map(a => {
    const lines = [''];
    for (const word of String(a.text).split(' ')) { const i = lines.length - 1; if (lines[i] && lines[i].length + word.length >= room) lines.push(word); else lines[i] += (lines[i] ? ' ' : '') + word; }
    most = Math.max(most, lines.length);
    return {...a, text: lines.join('<br>')};
  });
  lay.margin = {...lay.margin, b: 12 + 15 * most};
  lay.height = Math.min(lay.height, Math.ceil(lay.margin.t + lay.margin.b + inner * size(20) / size(16)));
}

/** A title longer than the window goes on more lines (it used to be cut off). */
function wrapTitle(lay, width) {
  const full = lay.title?.text ?? lay.title;
  if (typeof full === 'string') {
    const [head, ...rest] = full.split('<br>'), lines = [''], room = Math.max(24, Math.floor(width / 8.5));
    for (const word of head.split(' ')) { const i = lines.length - 1; if (lines[i] && lines[i].length + word.length >= room) lines.push(word); else lines[i] += (lines[i] ? ' ' : '') + word; }
    if (lines.length > 1) {
      lay.title = {...(lay.title?.text ? lay.title : {}), text: [...lines, ...rest].join('<br>'), font: {size: 13}};
      lay.margin = {...lay.margin, t: (lay.margin?.t ?? 40) + 17 * (lines.length - 1)};
      if (lay.height) lay.height += 17 * (lines.length - 1);
    }
  }
}

/** A picture model's figures in a narrow window: strips of pictures fit it, grids of pictures get a least width (the window
 *  scrolls) and are as tall as their pictures, long titles wrap. -> {layout, width} */
function fitFigure(plot, width) {
  const lay = {...plot.layout}, axes = Object.keys(lay).filter(k => /^yaxis\d*$/.test(k)), panels = !!lay.images?.length;
  const strip = plot.data?.[0]?.type === 'image' && plot.data[0].source ? lay.annotations?.length || 0 : 0;
  const need = !strip && panels ? 88 * Math.min(5, axes.length) : 0, w = Math.max(need, width);
  if (strip) fitStrip(lay, plot.data[0], strip, width);
  const full = lay.title?.text ?? lay.title;
  if (panels) {
    const rows = new Set(axes.map(k => lay[k].domain?.[1])).size;
    lay.height = 120 + rows * (Math.min(200, w / Math.max(3, Math.min(5, axes.length))) + 60);
    lay.margin = {...lay.margin, b: 40};                                  // the last row's two-line captions
  }
  if (plot.data?.[0]?.type === 'surface') lay.scene = {...lay.scene, camera: {eye: {x: 1.7, y: 1.7, z: 1.25}}};     // room for the axis names
  if (lay.scene && lay.showlegend !== false && plot.data?.length > 1) { lay.legend = {...lay.legend, orientation: 'h', y: 0, yanchor: 'top'}; lay.margin = {...lay.margin, r: 0, b: Math.max(36, lay.margin?.b ?? 0)}; }     // beside a 3D plot the names are cut off
  wrapTitle(lay, width);
  if (lay.title) {                                                          // the title sits under Plotly's toolbar, not behind it
    const t = typeof lay.title === 'string' ? {text: lay.title} : lay.title;
    lay.title = {...t, yref: 'container', y: 1, yanchor: 'top', pad: {t: BAR}};
    lay.margin = {...lay.margin, t: (lay.margin?.t ?? 40) + BAR};
    if (lay.height) lay.height += BAR;
  }
  return {layout: lay, width: need};
}

/** Logit lens in one plain line: the answer, since which layer it stays on top, and when it was first there. `who` names the run when runs are compared. */
function lensLine(d, who = '') {
  const ans = d?.last_layer_top1; if (typeof ans !== 'string' || !d.last_top?.length) return '';
  const top = d.last_top.map(l => l[0][0]); top[top.length - 1] = ans;        // the last layer is the model's own answer (ties included)
  let from = top.length - 1; while (from && top[from - 1] === ans) from--;
  return `<p class="rx-answer">${who}Next word: <b>${esc(`"${ans.replace(/\n/g, '\\n')}"`)}</b>. It is the top guess from layer ${from} on (first time at layer ${top.indexOf(ans)}).</p>`;
}

/** Render a tool result ({text, table, table2, tables[], plots[], data, artifacts[], run_id, error, trace}) into el. */
export function renderResult(r, el, labelAt) {
  if (['latent_map', 'latent_map_picture'].includes(r.data?.kind) && !r.error) return padResult(r, el);
  let h = '';
  if (r.run_id) h += `<p class="faint rx-meta">run #${esc(r.run_id)}${r.status ? ` · ${esc(r.status)}` : ''}</p>`;
  if (r.error) h += `<p class="err">${esc(r.error)}</p>` + (r.trace ? `<details><summary>trace</summary><pre>${esc(r.trace)}</pre></details>` : '');
  if (!r.error) h += lensLine(r.data);
  if (r.text) h += `<pre class="rx-text">${esc(r.text).replace(/max\|diff\| = [\d.]+(e[+-]\d+)?/, '<span class="hint" title="Self-check: the largest gap between the last layer read this way and the real output of the model (0 = they agree)">$&</span>')}</pre>`;
  const tabs = [r.table, r.table2, ...(r.tables || [])].filter(t => t?.columns), specs = tabs.map(t => patchSpec(t, r));
  tabs.forEach((t, ti) => { h += tableHtml(t, specs[ti], ti); });
  const plots = r.plots || [];
  if (plots.length && typeof Plotly === 'undefined') h += '<p class="err">Plotly failed to load (/static/plotly.min.js): plots skipped.</p>';
  else plots.forEach(() => { h += '<div class="rx-plot"></div>'; });
  if (r.artifacts?.length) h += '<p class="rx-arts">Saved artifacts: ' + r.artifacts.map(a => `<button class="link" data-art="${esc(a)}">#${esc(a)}</button>`).join(' ') + '</p>';
  if (r.data?.patch_grid && store.state.model?.vlm) h += '<p class="rx-arts"><button type="button" class="link" data-showimg>show on image</button></p>';
  if (r.data !== undefined) h += `<details><summary>data</summary><pre>${esc(JSON.stringify(r.data, null, 1))}</pre></details>`;
  el.innerHTML = h;
  if (r.labeling) labelPanel(r, el, (at, res) => renderResult({...r, ...res}, el, at), labelAt);
  el.querySelectorAll('.rx-show').forEach(b => { b.onclick = () => { const sp = specs[+b.dataset.pt], hit = sp?.at(tabs[+b.dataset.pt].rows[+b.dataset.pi]); if (hit) showPatch(sp, hit, b); }; });
  el.querySelectorAll('[data-art]').forEach(b => { b.onclick = () => store.select(`art:${b.dataset.art}`); });
  el.querySelectorAll('[data-showimg]').forEach(b => { b.onclick = () => { try { window.dispatchEvent(new CustomEvent('wb:toolresult', {detail: {tool: r.tool || 'result', res: r}})); } catch { /* never block a result */ } }; });
  if (typeof Plotly !== 'undefined') {
    el.querySelectorAll('.rx-plot').forEach((div, i) => {
      const fit = modelSide() === 'picture' ? fitFigure(plots[i], div.clientWidth || 320) : {layout: {...plots[i].layout}};
      if (modelSide() !== 'picture') {
        const one = fit.layout.title; wrapTitle(fit.layout, div.clientWidth || 320);
        if (fit.layout.title !== one) {                                 // wrapped: keep it below Plotly's toolbar
          fit.layout.title = {...fit.layout.title, yref: 'container', y: 1, yanchor: 'top', pad: {t: BAR}};
          fit.layout.margin = {...fit.layout.margin, t: fit.layout.margin.t + BAR}; if (fit.layout.height) fit.layout.height += BAR;
        }
      }
      // a plot that asks for a fixed height gets a box that tall, otherwise it spills over the plot below it
      const h = fit.layout?.height; if (h) { div.style.height = `${h}px`; if (h < 340) div.style.minHeight = '0'; }
      const lay = darkLayout(fit.layout); if (!lay.colorway) lay.colorway = COLORWAY;
      if (fit.width > div.clientWidth) div.style.minWidth = `${fit.width}px`;
      Plotly.newPlot(div, plots[i].data, lay, {responsive: true, displaylogo: false, ...(modelSide() === 'picture' && matchMedia('(hover: none)').matches ? {displayModeBar: false} : {})});      // on touch screens: expand
      plotTools(div, i, r);
      if (div.style.minWidth) { const box = document.createElement('div'); box.className = 'rx-wide'; div.before(box); box.append(div); }
    });
  }
}

// ---- schema-driven tool forms ----
let formSeq = 0;

function field(name, p, dlId) {
  if (p.hidden || (p.only_kind && p.only_kind !== modelKind())) return '';                                     // filled by code, not by a person
  const desc = p.description || (name === 'use_stack' ? 'run with the edits on the Stack (off = the plain model)' : '');
  const help = desc ? `<span class="tf-help">${esc(desc)}</span>` : '';
  const row = `tf-row${otherSide(p) ? ' tf-noside' : ''}`;                  // "on": a field of text or of picture models only
  const def = p.default ?? '';
  const enumVals = p.enum || p.anyOf?.find(a => a.enum)?.enum;
  const list = p.choices ? ` data-pick autocomplete="off"` : '';
  let input;
  if (p.type === 'boolean') {
    return `<div class="${row} tf-bool" data-tour="field:${esc(name)}"><label><input type="checkbox" name="${esc(name)}" ${def ? 'checked' : ''}> <span class="tf-name${name === 'use_stack' ? ' hint' : ''}"${name === 'use_stack' ? ` title="${esc(desc)}"` : ''}>${esc(name)}</span></label>${help}</div>`;
  }
  if (enumVals) input = `<select name="${esc(name)}">${enumVals.filter(v => store.state.model?.vlm || typeof v !== 'string' || !(v.startsWith('vis_') || v === 'proj_out')).map(v => `<option ${v === def ? 'selected' : ''}>${esc(v)}</option>`).join('')}</select>`;
  else if (p.multiline) input = `<textarea name="${esc(name)}" rows="3">${esc(def)}</textarea>`;
  else if (p.type === 'integer' || p.type === 'number') input = `<input type="number" step="any" name="${esc(name)}" value="${esc(def)}"${list}>`;
  else input = `<input type="text" name="${esc(name)}" value="${esc(def)}"${list}>`;
  if (p.choices) input += `<datalist id="${dlId}" data-kind="${esc(p.choices)}" data-for="${esc(name)}"></datalist>`;
  if (p.upload) input += `<span class="tf-upload-row"><button type="button" class="tf-upload" data-for="${esc(name)}"${p.multi_upload ? ' data-multi="1"' : ''}>${p.multi_upload ? 'Upload files…' : 'Upload file…'}</button><input type="file" class="tf-file" hidden${p.multi_upload ? ' multiple' : ''}><span class="tf-upmsg faint"></span></span>`;
  if (p.curve_editor) input += `<div class="tf-curve" data-for="${esc(name)}"></div>`;
  const oh = p.option_help ? `<span class="tf-opthelp" data-for="${esc(name)}"></span>` : '';
  return `<div class="${row}" data-tour="field:${esc(name)}"><label><span class="tf-name">${esc(name)}</span>${help}${input}</label>${oh}</div>`;
}

function setValue(el, v) {
  if (el.type === 'checkbox') el.checked = !!v;
  else el.value = v !== null && typeof v === 'object' ? JSON.stringify(v) : v;
}

/** A hidden input that was passed back in (History, replay): one read-only line, so it is seen and sent again. */
function carried(name, value, cls) {
  let what = String(value);
  try {
    const p = JSON.parse(value), n = String(p.dims).split(/[,\s]+/).filter(Boolean).length;
    what = `${p.site === 'proj_out' ? 'projector' : `${p.site.startsWith('vis_') ? 'V' : 'L'}${p.layers}`} ${p.site}, ${n} unit${n === 1 ? '' : 's'}`;
  } catch (e) { /* not the usual form: show it as it is, the server says what is wrong */ }
  const row = document.createElement('div'), inp = document.createElement('input');
  row.className = cls; row.textContent = `${name}: ${what}`;
  inp.type = 'hidden'; inp.name = name; inp.value = value; row.append(inp);
  return row;
}

/** `part` (model / text / vae) is offered only where the model has them. */
function forKind(tool) {
  const props = fitPicture(tool, forModel(tool)), s = store.state.structure;
  if (!['stack_add', 'stack_bypass'].includes(tool.name) || !props.part) return props;
  if ((modelKind() === 'dit' && !s?.model?.video) || (modelKind() === 'unet' && store.state.model?.text)) return props;
  const {part, ...rest} = props;
  return rest;
}

/** On a UNet or an image transformer: a UNet's own sites, and layer defaults (14, "10-17": a deep text model's) that exist here.
 *  A UNet's units differ in width, so its default is one unit, the middle one. */
function fitPicture(tool, props) {
  const s = store.state.structure, kind = modelKind(), n = s?.layers?.length;
  if (modelSide() !== 'picture' || !n || tool.name === 'stack_add') return props;
  const out = Object.fromEntries(Object.entries(props).map(([k, p]) => [k, p.picture_default == null ? p : {...p, default: p.picture_default}])), unet = kind === 'unet', m = unet ? s.layers.findIndex(l => l.unit?.stage === 'mid') : -1, mid = m < 0 ? n >> 1 : m;
  for (const k of ['layer', 'layers']) {
    const nums = String(out[k]?.default ?? '').match(/^\d[\d\s,-]*$/)?.[0].match(/\d+/g)?.map(Number);
    if (nums && (unet ? nums.some(v => v > 0) : Math.max(...nums) >= n)) out[k] = {...out[k], default: k === 'layer' ? mid : String(mid)};
  }
  const L = mid ?? 0, pair = [...Array(n - 1).keys()].sort((a, b) => Math.abs(a - L) - Math.abs(b - L)).find(a => !unet || ['res', 'ch_in', 'ch_out'].every(k => s.layers[a].unit?.[k] === s.layers[a + 1].unit?.[k])) ?? L;
  if (out.layers && tool.name === 'train_clt') out.layers = {...out.layers, default: n > 1 ? `${pair}-${pair + 1}` : '0'};     // neighbours on one grid
  if (out.sources) out.sources = {...out.sources, default: [pair, Math.min(n - 1, pair + 1)].map(l => `${l} ${unet ? 'block_out' : 'resid_post'} base`).join('\n')};
  if (unet && tool.name === 'train_transcoder') for (const k of ['in_site', 'out_site']) if (out[k]?.unet_enum) out[k] = {...out[k], enum: out[k].unet_enum};
  fitCircuits(tool, out, s, unet, mid, pair);
  if (unet && !store.state.model.text) {                                   // the weight tools on a UNet that takes no prompt
    if (tool.name === 'perturb_landscape' && out.prompt) out.prompt = {...out.prompt, hidden: true};
    if (['weight_direction', 'weight_compare'].includes(tool.name) && out.prompts) out.prompts = {...out.prompts, description: 'for grad directions only: this UNet takes no prompt, each line makes one more picture (the next seed)'};
  }
  const p = out.site;
  if (unet && p?.unet_enum && !['train_vae', 'vae_size_sweep'].includes(tool.name)) {
    const list = p.unet_enum.filter(v => !['cross_out', 'ff_out'].includes(v) || v in (s.sites || {}));
    out.site = {...p, enum: list, default: list.includes(p.default) ? p.default : 'block_out'};
  }
  return out;
}

// the circuit tools and views on a picture model (their other fields come with the schema)
const CIRCUITS = ['activation_patching', 'attribution_patching', 'head_ablation_scan', 'neuron_attribution', 'circuit_graph', 'circuit_diff', 'feature_graph', 'clt_graph',
  'graph_edit', 'attention', 'layer_stats', 'activation_pca_3d', 'layer_trajectory_3d', 'stack_head_curve'];
const headsAt = (s, l) => s.layers[l]?.unit ? (s.layers[l].unit.sites.includes('attn_out') ? s.layers[l].unit.heads : 0) : s.model.n_heads;
function fitCircuits(tool, out, s, unet, mid, pair) {
  if (!CIRCUITS.includes(tool.name)) return;
  const set = (k, v) => { if (out[k]) out[k] = {...out[k], ...v}; }, text = !unet || !!store.state.model.text, n = s.layers.length;
  set('src_layer', {default: pair}); set('dst_layer', {default: Math.min(n - 1, pair + 1)});
  set('along', {enum: ['layers', 'steps']});
  if (unet && ['activation_patching', 'attribution_patching', 'circuit_diff'].includes(tool.name))
    set('site', {enum: ['block_out', 'res_out', 'attn_out', 'cross_out', 'ff_out'].filter(v => !['cross_out', 'ff_out'].includes(v) || v in (s.sites || {})), default: 'block_out', description: 'where in the unit'});
  if (out.analysis) {
    const list = out.analysis.enum.filter(v => v !== 'logit_metric' && (unet || v !== 'neuron_attribution') && (text || v !== 'activation_patching'));
    set('analysis', {enum: list, default: list[0]});
  }
  if (tool.name === 'stack_head_curve') {
    const able = [...Array(n).keys()].filter(l => headsAt(s, l)).sort((a, b) => Math.abs(a - (mid ?? 0)) - Math.abs(b - (mid ?? 0)));
    set('layer', {default: able[0]});
  }
  if (text) return;                                           // a UNet without a prompt: no prompt fields
  for (const k of ['prompt', 'clean', 'corrupt', ...(tool.name.endsWith('_graph') ? ['prompts', 'dataset'] : [])]) set(k, {hidden: true});
  if (!tool.name.endsWith('_graph')) set('prompts', {description: 'this UNet takes no prompt: each line makes one more picture (the next seed)'});
}

const PART_SITES = {text: ['resid_post', 'attn_out', 'mlp_out'], vae: ['block_out']};
/** stack_add on the text encoder or the VAE decoder: their own sites and positions, and no denoising steps (both run once). */
function wirePart(f, prefill) {
  const part = f.elements.namedItem('part'), site = f.elements.namedItem('site');
  if (!part || !site) return;
  const row = k => f.elements.namedItem(k)?.closest('.tf-row'), help = k => row(k)?.querySelector('.tf-help');
  const own = {site: site.innerHTML, layers: help('layers')?.textContent, positions: help('positions')?.textContent, dims: help('dims')?.textContent};
  const text = {text: {layers: 'layers of the text encoder, e.g. 3 | 2-5 | all', positions: 'all | token numbers of the prompt, e.g. 1,2', dims: 'channels, e.g. 5,99 (blank = all)'},
    vae: {layers: 'units of the VAE decoder, 0 = the first, e.g. 3 | 2-5 | all', positions: 'all | pixels of the unit’s map, row × width + column', dims: 'channels, e.g. 5,99 (blank = all)'}};
  const upd = () => {
    const p = part.value, was = site.value;
    site.innerHTML = PART_SITES[p] ? PART_SITES[p].map(v => `<option>${v}</option>`).join('') : own.site;
    if ([...site.options].some(o => o.value === was)) site.value = was;
    for (const k of ['layers', 'positions', 'dims']) if (help(k)) help(k).textContent = text[p]?.[k] ?? own[k];
    const steps = f.elements.namedItem('steps');
    if (steps) { row('steps').style.display = PART_SITES[p] ? 'none' : ''; if (PART_SITES[p]) steps.value = ''; }
  };
  part.addEventListener('change', upd); upd();
  if (prefill.site && PART_SITES[part.value]) site.value = prefill.site;
}

/** On a UNet, stack_add offers the UNet's sites and edit kinds and numbers units instead of layers; the VAE trainers offer the unit output.
 *  Any other model: the schema as it is. */
function forModel(tool) {
  const props = tool.schema?.properties || {}, s = store.state.structure;
  if (modelKind() === 'dit' && ['text_to_image', 'dit_block_scan'].includes(tool.name) && s?.model) {     // the model's own defaults
    const out = {...props};
    if (s.model.video) for (const k of ['guidance', 'negative']) if (out[k]) out[k] = {...out[k], hidden: true, default: k === 'guidance' ? s.model.guidance : ''};     // no uncond call
    if (out.guidance && s.model.guidance != null) out.guidance = {...out.guidance, default: s.model.guidance};
    if (tool.name === 'text_to_image' && s.model.steps) out.steps = {...out.steps, default: s.model.steps};
    return out;
  }
  if (modelKind() === 'dit' && tool.name === 'stack_add' && s?.sites) {       // its own sites, token positions and denoising steps
    const out = {...props};
    if (out.site) out.site = {...out.site, enum: Object.keys(s.sites), default: 'resid_post'};
    if (out.layers) out.layers = {...out.layers, default: '0', description: `block 0-${s.layers.length - 1}, e.g. 14 | 20-27 | all`};
    if (out.positions) out.positions = {...out.positions, description: s.model?.video && !s.model.cross ? 'all | text (prompt) | image (the video) | numbers: click a square of the front frame to add its number' : s.model?.video ? 'all | image (the video) | numbers: click a square of the front frame to add its number (the prompt is not in the stream)' : 'all | text (prompt) | image (picture) | numbers: click a square of the picture to add its number'};
    if (out.steps) out.steps = {...out.steps, only_kind: undefined, description: 'denoising steps, e.g. 6-11 (blank = all)'};
    return out;
  }
  if (!['unet', 'image_vae'].includes(modelKind()) || s?.kind !== modelKind()) return props;
  if (tool.name === 'train_vae' || tool.name === 'vae_size_sweep') {
    const sites = k => ({...props[k], enum: props[k].unet_enum, default: props[k].unet_enum[0]});
    return {...props, in_site: sites('in_site'), out_site: sites('out_site')};
  }
  if (tool.name === 'text_to_image' && s.model?.text) {                      // the model's own size, steps and guidance
    const out = {...props};
    for (const k of ['size', 'steps', 'guidance']) if (out[k]) out[k] = {...out[k], default: s.model[k]};
    return out;
  }
  if (tool.name !== 'stack_add') return props;
  const kinds = ['add', 'set_proj', 'ablate_dir', 'scale', 'zero', 'set_dims', 'ablate_heads', ...(s.kind === 'unet' ? ['sae_clamp', 'tc_replace', 'clt_replace', 'clt_clamp'] : [])], out = {...props};
  const has = v => !['cross_out', 'ff_out'].includes(v) || v in (s.sites || {});       // a text-guided UNet's own
  if (out.site) out.site = {...out.site, enum: (out.site.unet_enum || Object.keys(s.sites || {})).filter(has), default: 'block_out', description: 'where in the unit'};
  if (out.kind?.enum) out.kind = {...out.kind, enum: out.kind.enum.filter(k => kinds.includes(k))};
  if (out.layers) out.layers = {...out.layers, default: '0', description: `unit index 0-${s.layers.length - 1}, as in the 3D view`};
  if (out.steps && s.kind === 'image_vae') out.steps = {...out.steps, hidden: true};        // no denoising steps
  if (out.positions) out.positions = {...out.positions, description: 'all | pixels of the feature map, row × width + column, e.g. 0,1,33'};
  if (out.dims) out.dims = {...out.dims, description: 'channels, e.g. 5,99 (blank = all)'};
  return out;
}

/** Build a form element for a tool schema ({name, schema.properties}). prefill = {field: value}; unknown keys are skipped.
 *  form.ready resolves once the datalist choices are loaded (and the first choice pre-filled where the field has no value). */
export function toolForm(tool, prefill = {}) {
  if (tool.name === 'stack_bypass' && ['block', 'attn', 'mlp'].includes(prefill?.part)) { const {part, ...rest} = prefill; prefill = {...rest, skip: part}; }     // before 2.0 `part` said what is skipped
  const props = forKind(tool), n = ++formSeq;
  const f = document.createElement('form');
  f.className = 'tf'; f.noValidate = true;
  f.innerHTML = Object.entries(props).map(([k, p]) => field(k, p, `dl${n}_${k}`)).join('') || '<p class="muted">This tool has no inputs.</p>';
  for (const [k, v] of Object.entries(prefill || {})) { const el = f.elements.namedItem(k); if (el && 'value' in el) setValue(el, v); }
  for (const [k, v] of Object.entries(prefill || {})) if (props[k]?.hidden && v) f.append(carried(k, v, 'tf-row'));
  wirePart(f, prefill || {});
  wireShowIf(f, props);
  wireVisLayerHelp(f, props);
  wireUpload(f, tool);
  wireCurve(f);
  wireImageBar(f, tool, Object.fromEntries(Object.entries(props).filter(([, p]) => !otherSide(p))));
  wireSide(f, tool);
  if (tool.name === 'stack_add') wireCoefScale(f, prefill || {});
  f.ready = Promise.all([...f.querySelectorAll('datalist')].map(async dl => {
    const k = dl.dataset.for, inp = f.elements.namedItem(k), kind = dl.dataset.kind;
    const opts = await loadOptions(dl);
    wirePicker(inp, dl);
    if (!inp || k in (prefill || {}) || props[k]?.optional || kind === 'uploads') return;   // blank / 0 / a file: the user's choice
    const ids = new Set(opts.map(o => String(o.value)));
    // first choice when empty, or when the default is not a real artifact id (e.g. 0). A blank direction only takes a saved vector
    const first = kind === 'directions' ? opts.find(o => String(o.value).startsWith('vector:')) : opts[0];
    if (first && (!inp.value || (kind.startsWith('artifacts:') && !ids.has(inp.value)))) inp.value = first.value;
  })).then(() => wireLinked(tool, f, prefill || {}));
  return f;
}

// Another kind of model (or another picture model) while the form is open: show that side's fields and take its layer and site defaults.
function wireSide(f, tool) {
  const key = () => modelSide() === 'picture' ? store.state.model.source : modelSide();
  let was = key(), seen = false;
  const off = store.on('structure', () => {
    if (f.isConnected) seen = true; else if (seen) return off();
    if (was === (was = key())) return;
    setTimeout(() => f.showIfUpdate?.());
    for (const [k, p] of Object.entries(forKind(tool))) {
      const el = f.elements.namedItem(k); if (!el) continue;
      el.closest('.tf-row')?.classList.toggle('tf-noside', otherSide(p));
      if (!['layer', 'layers', 'site', 'sources', 'in_site', 'out_site', 'src_layer', 'dst_layer'].includes(k) && p.picture_default == null) continue;
      if (el.tagName === 'SELECT' && p.enum) el.innerHTML = p.enum.filter(v => store.state.model?.vlm || !(v.startsWith('vis_') || v === 'proj_out')).map(v => `<option>${esc(v)}</option>`).join('');
      el.value = p.default ?? ''; el.dispatchEvent(new Event('input', {bubbles: true}));
    }
  });
}

async function loadOptions(dl) {
  let opts = await api('/api/choices/' + dl.dataset.kind).catch(() => []);
  if (dl.dataset.ext) opts = opts.filter(o => new RegExp(`\\.(${dl.dataset.ext})$`, 'i').test(String(o.value)));   // e.g. only pictures
  dl.innerHTML = opts.map(o => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join('');
  return opts;
}

// The list under a picker field. The browser's own datalist only shows options that match what is already in the box, so a
// filled field offered nothing else: here every option shows on focus, typing filters, and the list is re-read each time it opens.
let pressing = false;                                         // a mouse / touch press is in progress (see the blur handler below)
document.addEventListener('pointerdown', () => { pressing = true; }, true);
document.addEventListener('pointerup', () => { setTimeout(() => { pressing = false; }, 0); }, true);
document.addEventListener('pointercancel', () => { pressing = false; }, true);
function wirePicker(inp, dl) {
  if (!inp) return;
  const menu = document.createElement('div');
  menu.className = 'tf-menu'; menu.hidden = true; menu.setAttribute('role', 'listbox');
  inp.after(menu);
  let typed = false, at = -1, shown = [];
  const close = () => { menu.hidden = true; };
  const pick = v => { inp.value = v; close(); inp.dispatchEvent(new Event('input', {bubbles: true})); inp.dispatchEvent(new Event('change', {bubbles: true})); close(); };
  const draw = () => {
    const q = typed ? inp.value.trim().toLowerCase() : '';
    shown = [...dl.options].map(o => ({v: o.value, t: o.textContent || o.value})).filter(o => !q || `${o.v} ${o.t}`.toLowerCase().includes(q));
    menu.innerHTML = shown.map((o, i) => `<div role="option" class="${i === at ? 'at' : ''}${o.v === inp.value ? ' cur' : ''}" data-i="${i}">${esc(o.t)}</div>`).join('');
    menu.hidden = !shown.length || (typed && shown.length === 1 && shown[0].v === inp.value.trim());   // typed an exact match: nothing left to pick
    menu.querySelector('.at')?.scrollIntoView({block: 'nearest'});
  };
  const open = async () => { typed = false; at = -1; draw(); await loadOptions(dl); if (document.activeElement === inp) draw(); };
  inp.addEventListener('focus', open);
  inp.addEventListener('click', () => { if (menu.hidden) open(); });
  // The menu sits in the flow and pushes the fields below it down. Closing it on blur (= on mousedown elsewhere) moved the button
  // under the pointer before mouseup, so the first click on e.g. Run was lost. While a press is in progress, close after it ends.
  inp.addEventListener('blur', () => {
    if (!pressing) return close();
    document.addEventListener('pointerup', () => setTimeout(close, 0), {once: true, capture: true});
  });
  inp.addEventListener('input', e => { if (e.isTrusted) { typed = true; at = -1; draw(); } });
  menu.addEventListener('mousedown', e => e.preventDefault());          // keep the focus in the input
  menu.addEventListener('click', e => { e.preventDefault(); const d = e.target.closest('[data-i]'); if (d) pick(shown[+d.dataset.i].v); });
  inp.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault(); if (menu.hidden) return void open();
      at = (at + (e.key === 'ArrowDown' ? 1 : shown.length - (at < 0 ? 0 : 1))) % shown.length; draw();
    } else if (e.key === 'Enter' && !menu.hidden && at >= 0) { e.preventDefault(); pick(shown[at].v); }
    else if (e.key === 'Escape' && !menu.hidden) { e.preventDefault(); e.stopPropagation(); close(); }
    else if (e.key === 'Tab') close();
  });
}

// Fields that belong together follow each other: the activations an SAE was trained on, a CLT's / vector's layers, and two
// pickers of the same kind start on two different artifacts. A value typed or passed in (lesson, replay) is never replaced.
function wireLinked(tool, f, prefill) {
  const el = k => f.elements.namedItem(k);
  const list = t => store.state.artifacts?.[t] || [];
  const byId = (t, k) => list(t).find(a => a.id === +el(k)?.value);
  const mine = new Set(Object.keys(prefill));
  f.addEventListener('input', e => { if (e.isTrusted && e.target.name) mine.add(e.target.name); });
  const set = (k, v) => { const x = el(k); if (x && !mine.has(k) && v !== undefined && v !== null) x.value = String(v); };
  const follow = (src, fn) => { const x = el(src); if (!x) return; fn(); x.addEventListener('change', fn); x.addEventListener('input', fn); };

  if (tool.name === 'compare_snapshots' || tool.name === 'direction_transfer') {
    const [a, b] = list('snapshot'); if (a && b) { set('snapshot_a', b.id); set('snapshot_b', a.id); }
  }
  if (tool.name === 'feature_graph') {
    const all = [...list('sae'), ...list('transcoder')].sort((a, b) => b.id - a.id), dst = all[0];
    const src = all.find(a => a.meta?.layer < dst?.meta?.layer) || all[1];
    if (src) { set('src_sae', src.id); set('dst_sae', dst.id); }
  }
  if (el('acts') && el('sae')) follow('sae', () => {
    const id = byId('sae', 'sae')?.meta?.acts_artifact;
    if (list('acts').some(a => a.id === id)) set('acts', id);
  });
  // a picture dataset only makes sense with vision sites: choosing one moves the site field(s) to the vision-encoder equivalent
  // (unless the user already picked a vis_* site / typed it), and back when a text dataset is chosen again
  if (store.state.model?.vlm && el('dataset') && ['collect_activations', 'train_transcoder', 'train_vae', 'vae_size_sweep'].includes(tool.name)) {
    const auto = new Set(), isVis = v => String(v).startsWith('vis_') || v === 'proj_out';
    follow('dataset', async () => {
      const imgs = new Set((await api('/api/choices/datasets:images').catch(() => [])).map(o => String(o.value))), img = imgs.has(String(el('dataset').value));
      const move = (k, toVis, toText) => {
        const x = el(k); if (!x || mine.has(k)) return;
        if (img && !isVis(x.value)) { x.value = toVis; auto.add(k); }
        else if (!img && auto.has(k) && isVis(x.value)) { x.value = toText; auto.delete(k); }
        else return;
        x.dispatchEvent(new Event('change', {bubbles: true}));
      };
      if (tool.name === 'collect_activations') move('site', 'vis_resid_post', 'resid_post');
      else if (tool.name === 'train_transcoder') { move('in_site', 'vis_mlp_in', 'mlp_in'); move('out_site', 'vis_mlp_out', 'mlp_out'); }
      else { move('in_site', 'vis_resid_post', 'resid_post'); if (el('out_site')?.value !== 'same') move('out_site', 'vis_mlp_out', 'mlp_out'); }
    });
  }
  if (['train_transcoder', 'train_vae', 'vae_size_sweep'].includes(tool.name) && el('in_site') && el('out_site')) el('in_site').addEventListener('change', () => {
    const v = el('in_site').value.startsWith('vis_'), o = el('out_site');       // the output point follows the input's family
    if (mine.has('out_site') || o.value === 'same') return;
    if (v && !o.value.startsWith('vis_')) o.value = 'vis_mlp_out'; else if (!v && o.value.startsWith('vis_')) o.value = 'mlp_out';
  });
  // a vision SAE / transcoder has no token contexts, logit lens, text ablation or MoE routing: those fields would only confuse
  const textOnly = {feature_browser: ['ctx', 'n_logit_tokens', 'dedupe'],
    transcoder_features: ['max_length', 'ablate', 'ablate_texts', 'routing', 'use_stack', 'harmful', 'harmless', 'n_prompts'],
    sae_feature_report: ['max_length', 'ablate', 'ablate_texts', 'routing', 'use_stack', 'harmful', 'harmless', 'n_prompts']}[tool.name];
  if (textOnly) {
    const upd = () => {
      const a = el('sae') ? byId('sae', 'sae') : byId('transcoder', 'transcoder'), ac = el('acts') ? byId('acts', 'acts') : null;
      const vis = a?.meta?.modality === 'vision' || ac?.meta?.modality === 'vision';
      for (const k of textOnly) f.querySelector(`.tf-row[data-tour="field:${k}"]`)?.classList.toggle('tf-novis', vis);
    };
    for (const k of ['sae', 'transcoder', 'acts']) { const x = el(k); if (x) { x.addEventListener('change', upd); x.addEventListener('input', upd); } }
    upd();
  }
  if (tool.name === 'stack_head_curve' && modelSide() === 'picture' && store.state.structure) follow('layer', () => {     // all ones, one per head of that layer
    const l = el('layer').value, h = l === '' ? 0 : headsAt(store.state.structure, +l);
    set('factors', Array(h || 0).fill(1).join(','));
  });
  if (tool.name === 'graph_edit' && modelKind() === 'unet') follow('graph', () => {     // an edge edit needs one grid on both layers
    const m = byId('graph', 'graph')?.meta;
    if (m && unitOf(m.src_layer)?.res !== unitOf(m.dst_layer)?.res) set('action', 'clamp_src');
  });
  if (tool.name === 'clt_graph') follow('clt', () => {
    const L = byId('clt', 'clt')?.meta?.layers; if (L?.length > 1) { set('src_layer', L[0]); set('dst_layer', L[L.length - 1]); }
  });
  if (tool.name === 'direction_transfer') follow('vector', () => {
    const L = byId('vector', 'vector')?.meta?.layer; if (L !== undefined) { set('layer_a', L); set('layer_b', L); }
  });
}

// Draggable per-layer curve next to a field flagged curve_editor: one point per layer in the `layers` field, drag to paint the values,
// they are written back into the field as "v1,v2,..." (typing in either field redraws it).
function wireCurve(f) {
  f.querySelectorAll('.tf-curve').forEach(box => {
    const inp = f.elements.namedItem(box.dataset.for), lay = f.elements.namedItem('layers');
    if (!inp || !lay) return;
    const W = 460, H = 170, ml = 36, mr = 10, mt = 10, mb = 24, NS = 'http://www.w3.org/2000/svg';
    const nLay = () => store.state.model?.n_layers || 0;
    const layers = () => {
      const t = lay.value.trim().toLowerCase(), n = nLay(), out = [];
      if (!t || t === 'all') return [...Array(n).keys()];
      for (const part of t.split(',')) {
        const m = part.trim().match(/^(\d+)\s*-\s*(\d+)$/);
        if (m) for (let i = +m[1]; i <= +m[2]; i++) out.push(i); else if (/^-?\d+$/.test(part.trim())) { const v = +part; out.push(v < 0 ? v + n : v); }
      }
      return [...new Set(out)].sort((a, b) => a - b);
    };
    const vals = L => {
      const v = inp.value.split(',').map(x => parseFloat(x)).filter(x => !isNaN(x));
      return L.map((_, i) => v.length === 0 ? 0 : v.length === 1 ? v[0] : (v[i] ?? v[v.length - 1]));
    };
    let ymax = 1;
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="tf-curve-svg" role="img" aria-label="per-layer curve; drag to edit"></svg>
      <div class="tf-curve-btns"><span class="faint">drag the curve · </span><button type="button" data-p="flat">flat</button><button type="button" data-p="ramp">ramp</button><button type="button" data-p="bell">bell</button><button type="button" data-p="zero">zero</button></div>`;
    const svg = box.querySelector('svg');
    let L = [], V = [];
    const X = i => ml + (L.length < 2 ? (W - ml - mr) / 2 : i * (W - ml - mr) / (L.length - 1));
    const Y = v => mt + (H - mt - mb) * (1 - (v + ymax) / (2 * ymax));
    const write = () => { inp.value = V.map(v => +v.toFixed(3)).join(','); inp.dispatchEvent(new Event('input', {bubbles: true})); };
    function draw() {
      L = layers(); V = vals(L);
      ymax = Math.max(1, ...V.map(Math.abs)) * 1.25;
      const g = (t, a) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); return e; };
      svg.replaceChildren();
      const st = css('--border-strong') || '#555', tx = css('--text') || '#ddd', ac = css('--accent') || '#4ea1ff';
      svg.append(g('line', {x1: ml, x2: W - mr, y1: Y(0), y2: Y(0), stroke: st, 'stroke-dasharray': '3 3'}));
      for (const v of [-ymax, 0, ymax]) { const t = g('text', {x: ml - 4, y: Y(v) + 3, 'text-anchor': 'end', fill: tx, 'font-size': 9}); t.textContent = (+v.toFixed(2)); svg.append(t); }
      L.forEach((l, i) => { if (L.length <= 14 || i % Math.ceil(L.length / 12) === 0) { const t = g('text', {x: X(i), y: H - 8, 'text-anchor': 'middle', fill: tx, 'font-size': 9}); t.textContent = l; svg.append(t); } });
      svg.append(g('polyline', {points: V.map((v, i) => `${X(i)},${Y(v)}`).join(' '), fill: 'none', stroke: ac, 'stroke-width': 2}));
      V.forEach((v, i) => svg.append(g('circle', {cx: X(i), cy: Y(v), r: 4, fill: ac})));
    }
    const at = e => {                                  // pointer -> (nearest layer index, value)
      const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) * W / r.width, y = (e.clientY - r.top) * H / r.height;
      const i = Math.max(0, Math.min(L.length - 1, Math.round((x - ml) / ((W - ml - mr) / Math.max(L.length - 1, 1)))));
      const v = Math.max(-ymax, Math.min(ymax, ymax * (1 - 2 * (y - mt) / (H - mt - mb))));
      return [i, v];
    };
    let down = false, last = -1;
    svg.onpointerdown = e => { down = true; last = -1; svg.setPointerCapture(e.pointerId); svg.onpointermove(e); };
    svg.onpointermove = e => {
      if (!down || !L.length) return;
      const [i, v] = at(e);
      if (last >= 0 && last !== i) { const a = Math.min(i, last), b = Math.max(i, last); for (let k = a; k <= b; k++) V[k] = V[last] + (v - V[last]) * (k - last) / (i - last); }
      V[i] = v; last = i; write(); drawKeep();
    };
    svg.onpointerup = svg.onpointercancel = () => { down = false; };
    const drawKeep = () => { const vv = V.slice(); draw(); V = vv; };   // redraw from the dragged values without re-parsing a rounded field
    box.querySelectorAll('[data-p]').forEach(b => b.onclick = () => {
      L = layers(); const n = L.length;
      V = L.map((_, i) => ({flat: 1, ramp: n < 2 ? 1 : i / (n - 1), bell: Math.exp(-Math.pow((i - (n - 1) / 2) / Math.max(n / 4, 1), 2)), zero: 0})[b.dataset.p]) .map(x => x * (Math.max(1, ...vals(L).map(Math.abs))));
      write(); draw();
    });
    // ---- level 2: double-click a layer's point to open that layer's heads (one factor per head, drag the bars, then add to the Stack)
    const hbox = document.createElement('div'); hbox.className = 'tf-heads'; hbox.hidden = true; box.append(hbox);
    svg.addEventListener('dblclick', e => { if (L.length) openHeads(L[at(e)[0]]); });
    function openHeads(layer) {
      const nh = store.state.structure?.model?.n_heads || 16, F = Array(nh).fill(1), HW = 460, HH = 120, mx = 2;
      hbox.hidden = false;
      hbox.innerHTML = `<div><b>L${layer} heads</b> <span class="faint">drag each bar: 1 = unchanged, 0 = head off, 2 = doubled</span> <button type="button" class="hz">all 1</button> <button type="button" class="hadd">Add to Stack</button> <button type="button" class="hx">close</button></div><svg viewBox="0 0 ${HW} ${HH}" class="tf-curve-svg"></svg>`;
      const hs = hbox.querySelector('svg'), bw = (HW - 20) / nh, Yh = v => 8 + (HH - 28) * (1 - v / mx);
      const paint = () => {
        hs.replaceChildren();
        F.forEach((v, h) => {
          const r = document.createElementNS(NS, 'rect'); r.setAttribute('x', 10 + h * bw + 2); r.setAttribute('width', bw - 4); r.setAttribute('y', Yh(Math.max(v, 0))); r.setAttribute('height', Math.max(1, Yh(0) - Yh(Math.max(v, 0))));
          r.setAttribute('fill', Math.abs(v - 1) < 1e-6 ? (css('--border-strong') || '#667') : (css('--accent') || '#4ea1ff')); hs.append(r);
          const t = document.createElementNS(NS, 'text'); t.setAttribute('x', 10 + h * bw + bw / 2); t.setAttribute('y', HH - 8); t.setAttribute('text-anchor', 'middle'); t.setAttribute('font-size', 8); t.setAttribute('fill', css('--text') || '#ddd'); t.textContent = h; hs.append(t);
        });
        const one = document.createElementNS(NS, 'line'); one.setAttribute('x1', 10); one.setAttribute('x2', HW - 10); one.setAttribute('y1', Yh(1)); one.setAttribute('y2', Yh(1)); one.setAttribute('stroke', css('--text-3') || '#888'); one.setAttribute('stroke-dasharray', '3 3'); hs.append(one);
      };
      const setAt = e => { const r = hs.getBoundingClientRect(), x = (e.clientX - r.left) * HW / r.width, y = (e.clientY - r.top) * HH / r.height, h = Math.floor((x - 10) / bw); if (h < 0 || h >= nh) return; F[h] = +Math.max(0, Math.min(mx, mx * (1 - (y - 8) / (HH - 28)))).toFixed(2); if (Math.abs(F[h] - 1) < 0.05) F[h] = 1; paint(); };
      let dn = false; hs.onpointerdown = e => { dn = true; hs.setPointerCapture(e.pointerId); setAt(e); }; hs.onpointermove = e => { if (dn) setAt(e); }; hs.onpointerup = hs.onpointercancel = () => { dn = false; };
      hbox.querySelector('.hz').onclick = () => { F.fill(1); paint(); };
      hbox.querySelector('.hx').onclick = () => { hbox.hidden = true; };
      hbox.querySelector('.hadd').onclick = async () => {
        if (F.every(v => v === 1)) return toast('every head is still 1, nothing to add', 'err');
        const ok = await confirmDialog('Confirm head changes', `Add head scales for L${layer} (${F.map((v, h) => v === 1 ? null : `H${h}×${v}`).filter(Boolean).join(', ')}) to the Stack?`, 'Add to stack', false);
        if (!ok) return;
        try { await runTool('stack_head_curve', {layer, factors: F.join(',')}); toast(`added head scales for L${layer}`); poll(); } catch (er) { toast(er.message, 'err'); }
      };
      paint();
    }
    lay.addEventListener('input', draw); inp.addEventListener('change', draw);
    inp.addEventListener('input', e => { if (!e.isTrusted) return; draw(); });   // typing redraws; our own writes do not loop
    if (store.on) { const off = store.on('model', () => (lay.isConnected ? draw() : off?.())); }
    draw();
  });
}

// Vision-language models: an "image" bar on top of a tool form (Vision tools, and tools with a prompt / text field) to see, pick, upload
// or clear the active picture without leaving the form. It drives the set_image tool silently and follows store.state.model, so every
// open bar shows the same picture. A prompt field without the image token gets a one-line hint + "insert" button.
function wireImageBar(f, tool, props) {
  const textKey = ['prompt', 'prompts', 'text', 'texts'].find(k => props[k] && props[k].type !== 'boolean' && !props[k].enum);
  if (tool.name === 'set_image' || !store.state.model?.vlm || (tool.group !== 'Vision' && !textKey)) return;
  const bar = document.createElement('div');
  bar.className = 'tf-imgbar'; bar.dataset.tour = 'imagebar';
  bar.innerHTML = `<img class="tf-imgthumb" alt="" hidden><span class="tf-imgname"></span>
    <span class="tf-imgpickwrap"><input type="text" class="tf-imgpick" placeholder="pick an uploaded image…" autocomplete="off"><datalist data-kind="uploads" data-ext="png|jpe?g|gif|bmp|webp|tiff?"></datalist></span>
    <button type="button" class="tf-imgup">Upload image…</button><input type="file" accept="image/*" hidden>
    <label class="tf-imgmax" title="pictures bigger than this are shrunk (longer side, in pixels) when set; 0 = keep the original size">max side <input type="number" class="tf-imgmaxin" min="0" step="64" value="1024"></label>
    <button type="button" class="link tf-imgclear">clear</button><span class="tf-upmsg faint"></span>
    <span class="tf-imghint" hidden>the picture is only seen where <code class="tf-imgtok"></code> appears in the prompt <button type="button" class="link tf-imgins">insert <span class="tf-imgtok"></span></button></span>`;
  f.prepend(bar);
  const q = s => bar.querySelector(s), thumb = q('.tf-imgthumb'), nameEl = q('.tf-imgname'), pick = q('.tf-imgpick'), dl = q('datalist'), file = q('input[type=file]'),
        up = q('.tf-imgup'), maxIn = q('.tf-imgmaxin'), clr = q('.tf-imgclear'), msg = q('.tf-upmsg'), hint = q('.tf-imghint'), field = textKey ? f.elements.namedItem(textKey) : null;
  let shownVer = null, seen = false;
  const draw = () => {
    const m = store.state.model || {}, tok = '<image>';   // the server maps <image> to every VLM's own image token
    bar.hidden = !m.vlm;
    nameEl.textContent = m.image || 'no image set'; nameEl.title = m.image || '';
    clr.hidden = !m.image;
    const key = `${m.image || ''}|${m.image_version ?? 0}`;
    if (key !== shownVer) { shownVer = key; if (m.image) thumb.src = `/api/model/image?maxpx=72&v=${m.image_version ?? 0}`; else thumb.removeAttribute('src'); }
    thumb.hidden = !m.image;
    bar.querySelectorAll('.tf-imgtok').forEach(e => { e.textContent = tok; });
    hint.hidden = !field || !m.vlm || String(field.value).includes(tok);
  };
  thumb.onerror = () => { thumb.hidden = true; };
  const setImage = async (name) => {
    for (const b of [up, clr]) b.disabled = true; pick.disabled = true;
    try { await runTool('set_image', name ? {file: name, max_side: Math.max(0, parseInt(maxIn.value, 10) || 0)} : {file: ''}); await poll(); msg.textContent = ''; }
    catch (e) { toast(e.message, 'err'); }
    for (const b of [up, clr]) b.disabled = false; pick.disabled = false; draw();
  };
  wirePicker(pick, dl);
  pick.addEventListener('change', () => {
    const v = pick.value.trim(); pick.value = '';
    if (v && [...dl.options].some(o => o.value === v)) setImage(v);   // half-typed text is not an image
  });
  up.onclick = () => file.click();
  file.onchange = async () => {
    const fl = file.files[0]; if (!fl) return;
    up.disabled = true; msg.textContent = ` uploading ${fl.name}…`;
    try { const fd = new FormData(); fd.append('file', fl); const r = await api('/api/upload', {method: 'POST', body: fd}); up.disabled = false; await setImage(r.file); }
    catch (e) { toast(`upload failed: ${e.message}`, 'err'); msg.textContent = ''; }
    up.disabled = false; file.value = '';
  };
  clr.onclick = () => setImage('');
  q('.tf-imgins').onclick = () => {
    if (!field) return;
    field.value = `<image>\n${field.value}`;
    field.dispatchEvent(new Event('input', {bubbles: true})); field.dispatchEvent(new Event('change', {bubbles: true}));
    field.focus(); draw();
  };
  if (field) field.addEventListener('input', draw);
  const off = store.on('model', () => { if (bar.isConnected) seen = true; else if (seen) return off(); draw(); });   // every open bar follows the active image
  draw();
}

// 'Upload file…' button next to a field flagged upload: send the picked file to /api/upload, then put its stored name in the field.
function wireUpload(f, tool) {
  f.querySelectorAll('.tf-upload').forEach(btn => {
    const row = btn.parentElement, inp = row.querySelector('.tf-file'), msg = row.querySelector('.tf-upmsg');
    btn.onclick = () => inp.click();
    inp.onchange = async () => {
      if (btn.dataset.multi) {      // several files at once (e.g. pictures for an image dataset): one upload each, the field gets the comma-separated names
        const list = [...inp.files]; if (!list.length) return;
        btn.disabled = true; const names = []; const field = f.elements.namedItem(btn.dataset.for);
        try {
          for (const [i, file] of list.entries()) {
            msg.textContent = ` uploading ${i + 1} of ${list.length}: ${file.name}…`;
            const fd = new FormData(); fd.append('file', file);
            names.push((await api('/api/upload', {method: 'POST', body: fd})).file);
          }
          field.value = [...(field.value ? field.value.split(',').map(x => x.trim()).filter(Boolean) : []), ...names].join(', ');
          msg.textContent = ` uploaded ${names.length} file(s)`;
        } catch (e) { msg.textContent = ` upload failed after ${names.length}: ${e.message}`; field.value = [field.value, ...names].filter(Boolean).join(', '); }
        btn.disabled = false; inp.value = '';
        return;
      }
      const file = inp.files[0]; if (!file) return;
      btn.disabled = true; msg.textContent = ` uploading ${file.name} (${(file.size / 1048576).toFixed(1)} MB)…`;
      try {
        const fd = new FormData(); fd.append('file', file);
        const r = await api('/api/upload', {method: 'POST', body: fd});
        const field = f.elements.namedItem(btn.dataset.for); field.value = r.file;
        const nm = f.elements.namedItem('name');      // name the dataset after the file unless the user already typed one; a saved VAE carries its own name
        if (nm && tool.name !== 'load_vae' && (!nm.value || nm.value === 'my_dataset')) nm.value = r.file.replace(/\.[^.]+$/, '');
        const dl = f.querySelector(`datalist[data-for="${btn.dataset.for}"]`);
        if (dl && ![...dl.options].some(o => o.value === r.file)) dl.insertAdjacentHTML('beforeend', `<option value="${esc(r.file)}"></option>`);
        msg.textContent = ` uploaded: ${r.file}`;
      } catch (e) { msg.textContent = ` upload failed: ${e.message}`; }
      btn.disabled = false; inp.value = '';
    };
  });
}

// show_if (schema extra): a field is shown only while the named inputs match (list = any of; "x*" = prefix match).
// Fields that do not apply fold into one greyed "not used" line that can be opened; option_help explains the chosen option.
/** Vision-language models only: when a vis_* site is picked, the layer field means a vision-encoder block, so say so under its name. */
function wireVisLayerHelp(f, props) {
  const vis = store.state.structure?.vision;
  if (!store.state.model?.vlm || !vis || !props.site) return;
  const siteEl = f.elements.namedItem('site');
  if (!siteEl) return;
  for (const k of ['layer', 'layers']) {
    const row = props[k] && f.querySelector(`.tf-row[data-tour="field:${k}"] .tf-name`);
    if (!row) continue;
    const h = document.createElement('span'); h.className = 'tf-help tf-vishelp'; h.hidden = true;
    h.textContent = `vision block index 0..${(vis.n_layers || 1) - 1}`;
    row.after(h);
    const upd = () => { h.hidden = !String(siteEl.value).startsWith('vis_'); };
    siteEl.addEventListener('change', upd); upd();
  }
}

function wireShowIf(f, props) {
  const cond = Object.entries(props).filter(([, p]) => p.show_if);
  const helps = Object.entries(props).filter(([, p]) => p.option_help);
  if (!cond.length && !helps.length) return;
  const val = k => { const el = f.elements.namedItem(k); return el ? String(el.type === 'checkbox' ? el.checked : el.value) : ''; };
  const ok = rule => Object.entries(rule).every(([k, want]) => [].concat(want).some(w => String(w).endsWith('*') ? val(k).startsWith(String(w).slice(0, -1)) : val(k) === String(w)));
  let foot = null, open = false;
  if (cond.length) {
    foot = document.createElement('button'); foot.type = 'button'; foot.className = 'tf-unused';
    foot.onclick = () => { open = !open; update(); };
    f.append(foot);
  }
  const order = [...f.querySelectorAll(':scope > .tf-row')];     // original field order
  let sig = null;
  function update() {
    const off = [], rule = Object.fromEntries(cond), on_ = [];
    for (const r of order) {
      const k = r.dataset.tour.slice(6), p = rule[k], on = !p || ok(p.show_if);
      r.classList.toggle('tf-off', !on); r.hidden = !on && !open;
      (on ? on_ : off).push(r);
    }
    if (foot) {
      // only move rows when the used/unused split changed: re-inserting a row under the cursor makes the input lose focus mid-typing
      const now = on_.map(r => r.dataset.tour).join('|');
      if (now !== sig) { sig = now; on_.forEach(r => f.insertBefore(r, foot)); f.append(foot, ...off); }
      const why = Object.keys(cond[0][1].show_if).map(k => `${k} = ${val(k)}`).join(', ');
      const count = off.filter(r => !r.classList.contains('tf-noside')).length;
      foot.hidden = !count;
      foot.textContent = open ? `▾ hide the ${count} field(s) not used for ${why}` : `▸ ${count} field(s) not used for ${why} (hidden)`;
    }
    for (const [k, p] of helps) { const h = f.querySelector(`.tf-opthelp[data-for="${CSS.escape(k)}"]`); if (h) h.textContent = p.option_help[val(k)] || ''; }
  }
  f.addEventListener('input', update); f.addEventListener('change', update);
  f.showIfUpdate = update;                              // for code that sets values programmatically (tutorial, prefill)
  update();
}

// Add intervention, kind add: a coef only means something relative to how big the activations are at that layer (a saved
// vector is usually unit length). When a vector is picked, fill its layer and coef = 0.5 x the typical activation size there
// (the steer sweep's "+0.5, units norm" row), and keep a live note "coef = k x typical size". Typed values are never overwritten.
const normCache = {};
async function typicalNorm(layer, site) {
  const k = `${store.state.model?.source}|${site}|${layer}`;
  if (!(k in normCache)) normCache[k] = api(`/api/resid_norm?layer=${layer}&site=${encodeURIComponent(site)}`).then(r => r.norm).catch(() => null);
  return normCache[k];
}
function wireCoefScale(f, prefill) {
  const el = k => f.elements.namedItem(k);
  const coef = el('coef'), layers = el('layers'), site = el('site'), dir = el('direction'), kind = el('kind');
  if (!coef || !layers || !dir || ['unet', 'image_vae'].includes(modelKind())) return;                // no typical size for a UNet's units
  let coefTyped = 'coef' in prefill, layersTyped = 'layers' in prefill, lastDir = null, seq = 0;
  const note = document.createElement('span'); note.className = 'tf-opthelp tf-coefnote';
  coef.closest('label').after(note);
  coef.addEventListener('input', e => { if (e.isTrusted) coefTyped = true; });
  layers.addEventListener('input', e => { if (e.isTrusted) layersTyped = true; });
  const firstLayer = () => { const m = String(layers.value).match(/-?\d+/); if (!m) return null; const n = store.state.model?.n_layers || 0, v = +m[0]; return v < 0 && n ? n + v : v; };
  async function update() {
    const my = ++seq;
    if (kind && kind.value !== 'add') { note.textContent = ''; return; }
    const vm = String(dir.value).match(/^vector:(\d+)$/);
    if (vm && dir.value !== lastDir) {                       // a new vector was picked: take its layer, then re-suggest the coef
      const meta = (store.state.artifacts?.vector || []).find(a => a.id === +vm[1])?.meta || {};
      if (!layersTyped && meta.layer != null) layers.value = String(meta.layer);
    }
    const L = firstLayer(), st = site?.value || 'resid_post';
    if (L == null) { note.textContent = ''; return; }
    const n = await typicalNorm(L, st); if (my !== seq) return;
    if (!n) { note.textContent = ''; return; }
    if (vm && dir.value !== lastDir && !coefTyped) { coef.value = (0.5 * n).toFixed(2); coef.dispatchEvent(new Event('input', {bubbles: true})); }
    lastDir = dir.value;
    const c = parseFloat(coef.value);
    note.textContent = Number.isFinite(c)
      ? `= ${(c / n).toFixed(2)} x the typical size of ${st} at L${L} (${n.toFixed(2)}). For a unit vector, ${(0.5 * n).toFixed(2)} matches the steer sweep's "+0.5" (units norm).`
      : `typical size of ${st} at L${L}: ${n.toFixed(2)}`;
  }
  ['direction', 'coef', 'layers', 'site', 'kind'].forEach(k => { const x = el(k); if (x) { x.addEventListener('input', update); x.addEventListener('change', update); } });
  f.ready?.then(update) ?? update();
  setTimeout(update, 0);
}

/** Read a tool form back into typed inputs (blank numbers are left out so the server default applies). */
export function collectForm(f, tool) {
  const out = {};
  for (const [k, p] of Object.entries(tool.schema?.properties || {})) {
    const el = f.elements.namedItem(k); if (!el || el.closest('.tf-noside')) continue;     // the other side's: not sent
    if (p.type === 'boolean') out[k] = el.checked;
    else if (p.type === 'integer') { const v = parseInt(el.value); if (el.value !== '' && !Number.isNaN(v)) out[k] = v; }
    else if (p.type === 'number') { const v = parseFloat(el.value); if (el.value !== '' && !Number.isNaN(v)) out[k] = v; }
    else out[k] = el.value;
  }
  return out;
}
