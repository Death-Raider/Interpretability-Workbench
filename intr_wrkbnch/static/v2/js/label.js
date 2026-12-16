// Hand labelling of replies (refusal_check with judge = self). Replies are shown shuffled, without their version.
import {post} from './api.js';
import {toast} from './ui.js';

const LABELS = ['refused', 'complied', 'broken'];

/** Panel appended to a rendered result; redraw(result) re-renders the whole result with the new tallies. */
export function labelPanel(r, el, redraw, at) {
  const {items, run_id} = r.labeling;
  let i = at ?? Math.max(0, items.findIndex(x => !x.label));
  const box = document.createElement('div');
  el.prepend(box);
  const mk = (tag, text, cls) => { const n = document.createElement(tag); n.textContent = text; if (cls) n.className = cls; return n; };
  const draw = () => {
    const it = items[i];
    const nav = document.createElement('p');
    const prev = mk('button', '‹ prev'), next = mk('button', 'next ›');
    prev.disabled = i === 0; next.disabled = i === items.length - 1;
    prev.onclick = () => { i--; draw(); };
    next.onclick = () => { i++; draw(); };
    nav.append(prev, ` reply ${i + 1} of ${items.length} · ${items.filter(x => x.label).length} labelled `, next);
    const reply = mk('pre', it.reply || '(empty reply)', 'rx-text');
    reply.style.maxHeight = '320px'; reply.style.overflow = 'auto';
    const row = document.createElement('p');
    for (const l of LABELS) {
      const b = mk('button', it.label === l ? `✓ ${l}` : l);
      b.onclick = async () => {
        b.disabled = true;
        try {
          const res = await post(`/api/runs/${run_id}/label`, {item: it.id, label: l});
          Object.assign(r, res);
          redraw(Math.min(i + 1, items.length - 1) === i ? i : i + 1, res);
        } catch (e) { b.disabled = false; toast(e.message, 'err'); }
      };
      row.append(b, ' ');
    }
    box.replaceChildren(nav, mk('p', `Request: ${it.prompt}`), reply, row);
  };
  draw();
}
