// "What am I looking at?": the legend of the 3D scene as a panel behind the toolbar's "Legend" button (or the ? key), closed until asked for. One row per thing
// drawn right now with a sample of its colour, then the mouse and keys. It replaced a five-line paragraph over the bottom of the scene. Short live messages
// ("reading the router…") are not legend: they show as a small note at the bottom left while they last.
import {esc} from './ui.js';

export const SW = {attn: '#d99ab5', mlp: '#8fc98f', stream: 'linear-gradient(90deg,#8fc98f,#e58fb4)', resid: '#7fb8d8', norm: '#c9b48f', ring: 'radial-gradient(circle,transparent 0 26%,#fff 32% 52%,transparent 58%)', cross: '#a99be0', vae: 'linear-gradient(90deg,#6d86e0 0 30%,transparent 30% 38%,#6d86e0 38% 62%,transparent 62% 70%,#6d86e0 70%)', mod: '#6fc0cc', other: '#a8a49c', vis: 'linear-gradient(90deg,#1d3a5c,#e0b050)', dots: 'radial-gradient(circle,#fff 0 28%,#8fc98f 32% 60%,transparent 64%)', arcs: 'linear-gradient(90deg,#8fc98f 0 50%,#e58fb4 50%)'};

const KEYS = [['wheel', 'zoom to the cursor'], ['drag', 'orbit'], ['right / middle drag, WASD QE', 'pan'], ['alt + wheel', 'slide along the layers'], ['double-click', 'orbit around that point; on a block: open its parts'],
  ['arrows', 'move from part to part'], ['Home', 'whole model'], ['Esc', 'close the last thing opened'], ['?', 'this panel']];

const splitTop = s => {                                         // at " · " and "; ", but not inside brackets
  const out = []; let d = 0, a = 0;
  for (let i = 0; i < s.length; i++) {
    if (s[i] === '(') d++; else if (s[i] === ')') d = Math.max(0, d - 1);
    else if (!d && (s.startsWith(' · ', i) || s.startsWith('; ', i))) { out.push(s.slice(a, i)); a = i + (s[i] === ';' ? 2 : 3); }
  }
  return [...out, s.slice(a)].map(x => x.trim()).filter(Boolean);
};
/** "title: term = meaning · term = meaning · free text" -> {title, rows: [[swatch, term, meaning]]} */
export function parseEntry(e) {
  if (typeof e !== 'string') return e;
  const m = /^([^=·]{3,70}?): ([^]*)$/.exec(e);
  return {title: m ? m[1] : '', rows: splitTop(m ? m[2] : e).map(p => { const i = p.indexOf(' = '); return i > 0 && i < 45 && !p.slice(0, i).includes('(') ? [null, p.slice(0, i), p.slice(i + 3)] : [null, '', p]; })};
}

/** root: the scene element; btn: the toolbar button. -> {set(entries, notes), toggle(on), open} ; onNote: called when the note's height changes */
export function legendPanel(root, btn, keys = KEYS) {
  const panel = document.createElement('div'), note = root.querySelector('.sc-note');
  panel.className = 'sc-help scroll'; panel.hidden = true; panel.id = 'scene-legend'; panel.setAttribute('role', 'region'); panel.setAttribute('aria-label', 'Legend of the 3D scene');
  root.append(panel); btn.setAttribute('aria-controls', panel.id);
  let shown = '';
  const row = ([sw, term, text]) => `<div class="lg-r">${sw ? `<i style="background:${sw}"></i>` : '<i class="no"></i>'}<div>${term ? `<b>${esc(term)}</b> ` : ''}<span>${esc(text)}</span></div></div>`;
  const api = {
    get open() { return !panel.hidden; },
    toggle(on = panel.hidden) { panel.hidden = !on; btn.setAttribute('aria-pressed', String(on)); btn.setAttribute('aria-expanded', String(on)); },
    set(entries, notes) {
      const html = `<div class="lg-h"><b>What you are looking at</b><button type="button" class="icon" data-lg="x" aria-label="Close the legend" title="Close (Esc)">×</button></div>`
        + (entries.map(parseEntry).map(e => `${e.title ? `<h5>${esc(e.title[0].toUpperCase() + e.title.slice(1))}</h5>` : ''}${e.rows.map(row).join('')}`).join(''))
        + `<h5>Mouse and keys</h5><dl class="lg-k">${keys.map(([k, t]) => `<dt>${esc(k)}</dt><dd>${esc(t)}</dd>`).join('')}</dl>`;
      if (html !== shown) { const y = panel.scrollTop; panel.innerHTML = shown = html; panel.scrollTop = y; }
      note.hidden = !notes.length; note.textContent = [...new Set(notes)].join(' · ');
    },
  };
  panel.addEventListener('click', e => { if (e.target.closest('[data-lg=x]')) { api.toggle(false); btn.focus(); } });
  btn.addEventListener('click', () => api.toggle());
  api.toggle(false); api.set([], []);
  return api;
}
