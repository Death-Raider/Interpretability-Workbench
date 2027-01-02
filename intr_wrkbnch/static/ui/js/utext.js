// A text-guided UNet's run controls in the U view (js/unet.js): the prompt bar, the step row (filled by unet.js), the prompt's words beside
// the right picture and, on a phone or with a unit open, a card with both pictures and the words. The look is dit.js's (css/dit.css).
import {store} from './store.js';
import {runTool, cancelJob} from './api.js';
import {toast} from './ui.js';
import {wordList} from './dit.js';

const phone = matchMedia('(max-width: 760px)');

/** o = {root, model (info), signal, changed() word picked, covered() pictures out of view, done() after a run} */
export function textRun({root, model, signal, changed, covered, done}) {
  const schema = store.state.tools.text_to_image?.schema?.properties || {};
  const native = model.size, lo = schema.size?.minimum ?? 256, hi = schema.size?.maximum ?? 2048;
  // the sizes the tool accepts, around the model's own (which is always offered: it is sent as "not given")
  const sizes = [...new Set([.5, .75, 1, 1.25, 1.5].map(f => f === 1 ? native : Math.round(native * f / 64) * 64).filter(s => s === native || (s >= lo && s <= hi)))].sort((a, b) => a - b);
  const first = {prompt: schema.prompt?.default || 'a red apple on a wooden table', negative: '', size: native, steps: model.steps, guidance: model.guidance, seed: 0};
  const dock = document.createElement('div');
  dock.className = 'dt-dock';
  const field = (k, label, attrs, cls = '') => `<label class="dt-f ${cls}"><span>${label}</span><input name="${k}" ${attrs}></label>`;
  dock.innerHTML = `
    <div class="dt-card" hidden>
      <figure><canvas class="dt-now" width="256" height="256" role="img" aria-label="What the model gets at this step"></canvas><figcaption>input</figcaption></figure>
      <figure><canvas class="dt-ahead" width="256" height="256" role="img" aria-label="The picture"></canvas><figcaption>output</figcaption></figure>
    </div>
    <form class="dt-bar" aria-label="Text to image" novalidate>
      <div class="dt-row">
        ${field('prompt', 'prompt', 'type="text" autocomplete="off"', 'dt-prompt')}
        ${field('negative', 'negative prompt', 'type="text" autocomplete="off" placeholder="nothing"', 'dt-neg dt-opt')}
      </div>
      <div class="dt-row">
        <label class="dt-f dt-opt"><span>size</span><select name="size">${sizes.map(s => `<option>${s}</option>`).join('')}</select></label>
        ${field('steps', 'steps', 'type="number" min="1" max="100" step="1"', 'dt-num dt-opt')}
        ${field('guidance', 'guidance', 'type="number" min="0" step="0.5"', 'dt-num dt-opt')}
        ${field('seed', 'seed', 'type="number" step="1"', 'dt-num dt-opt')}
        <button type="button" class="dt-more" aria-expanded="false">Settings</button>
        <button type="submit" class="primary dt-go">Generate</button>
        <span class="dt-est faint"></span>
        <span class="dt-job" hidden role="status"><span class="dt-track"><i></i></span><span class="dt-jobtext"></span><button type="button" class="dt-cancel">Cancel</button></span>
      </div>
      <div class="dt-row dt-steps un-steps" role="group" aria-label="Denoising steps" hidden></div>
    </form>`;
  const words = document.createElement('div');
  words.className = 'dt-words scroll'; words.hidden = true; words.setAttribute('role', 'group'); words.setAttribute('aria-label', 'Words of the prompt: where the picture looks at each');
  root.append(dock, words); root.classList.add('un-text');
  const form = dock.querySelector('form'), card = dock.querySelector('.dt-card'), go = form.querySelector('.dt-go'), jobEl = form.querySelector('.dt-job'), more = form.querySelector('.dt-more');
  const fill = s => { for (const k of Object.keys(first)) { const el = form.elements[k]; if (k === 'size' && s[k] && !sizes.includes(s[k])) el.add(new Option(s[k])); el.value = s[k] ?? first[k]; } };
  fill(first);
  const list = wordList(words, () => changed());
  let busy = false, job = null, filled = false, hasRun = false;
  const size = new ResizeObserver(() => root.style.setProperty('--dt-h', `${dock.offsetHeight}px`));
  size.observe(dock);

  const inCard = () => phone.matches || covered();
  function place() {
    card.hidden = !inCard() || !hasRun;
    card.classList.toggle('float', !phone.matches);
    if (inCard()) { if (words.parentNode !== card) card.append(words); words.style.cssText = ''; } else if (words.parentNode !== root) root.append(words);
  }
  phone.addEventListener('change', place, {signal});

  function progress() {
    go.disabled = busy; go.textContent = busy ? 'Generating…' : 'Generate';
    jobEl.hidden = !busy;
    if (!busy) return;
    const p = Math.round((job?.progress || 0) * 100);
    jobEl.querySelector('i').style.width = `${p}%`;
    jobEl.querySelector('.dt-jobtext').textContent = [job?.desc || 'starting', `${p}%`, job?.eta ? `${Math.round(job.eta)} s left` : ''].filter(Boolean).join(' · ');
    jobEl.querySelector('.dt-cancel').disabled = !job?.id;
  }
  form.addEventListener('submit', async e => {
    e.preventDefault();
    if (busy) return;
    const f = form.elements, num = k => f[k].value.trim() === '' ? first[k] : +f[k].value;
    const inputs = {prompt: f.prompt.value, negative: f.negative.value, ...(+f.size.value === native ? {} : {size: +f.size.value}), steps: num('steps'), guidance: num('guidance'), seed: num('seed'), compare_stack: true};
    busy = true; job = null; progress();
    try { await runTool('text_to_image', inputs, j => { job = j; if (!signal.aborted) progress(); }); }
    catch (err) { const cancelled = /cancel/i.test(err.message); toast(cancelled ? 'Generation cancelled' : err.message, cancelled ? '' : 'error'); }
    busy = false; if (!signal.aborted) { progress(); done(); }
  });
  jobEl.querySelector('.dt-cancel').addEventListener('click', () => job?.id && cancelJob(job.id).catch(e => toast(e.message, 'error')));
  more.addEventListener('click', () => more.setAttribute('aria-expanded', String(form.classList.toggle('dt-open'))));
  form.addEventListener('keydown', e => { if (!e.ctrlKey && !e.metaKey && e.target.matches('input, select')) e.stopPropagation(); });

  return {
    steps: form.querySelector('.un-steps'), place,
    submit: () => form.requestSubmit(),
    word: () => words.hidden ? null : list.shown,
    beside: () => hasRun && !phone.matches && !!words.children.length,
    /** The state of the kept run. The fields take its values the first time only: what is typed stays. */
    set(s) {
      hasRun = !!s.has_run;
      if (s.prompt != null && !filled) { fill(s); filled = true; }
      list.set(s.words || [], 'where the picture looks at it');
      place();
    },
    card(a, b) { for (const [sel, src] of [['.dt-now', a], ['.dt-ahead', b]]) dock.querySelector(sel).getContext('2d').drawImage(src, 0, 0); },
    caption(step, what) { const c = card.querySelectorAll('figcaption'); c[0].textContent = `input · step ${step}`; c[1].textContent = what; },
    /** Every drawn frame: the words stay beside the right picture. */
    frame(camera, sprite, stage) {
      if (inCard() || words.hidden) return;
      const p = sprite.position.clone().project(camera), q = sprite.position.clone();
      q.addScaledVector(q.clone().setFromMatrixColumn(camera.matrixWorld, 0), sprite.scale.x / 2).project(camera);
      const W = stage.clientWidth, H = stage.clientHeight, x = (q.x + 1) / 2 * W, y = (1 - p.y) / 2 * H;
      const seen = p.z < 1 && x > 0 && x - (q.x - p.x) * W < W && y > 0 && y < H;
      words.style.visibility = seen ? '' : 'hidden';
      if (!seen) return;
      const top = (root.querySelector('.sc-ctl')?.offsetHeight || 36) + 20;
      words.style.maxHeight = `${Math.max(80, H - top - 12)}px`;
      words.style.alignItems = 'flex-start';
      words.style.transform = `translate(${Math.round(Math.min(W - words.offsetWidth - 4, Math.max(x, x - (q.x - p.x) / 2 * W + 78) + 8))}px, ${Math.round(Math.max(top, Math.min(H - words.offsetHeight - 8, y - words.offsetHeight / 2)))}px)`;
    },
    destroy() { size.disconnect(); dock.remove(); words.remove(); },
  };
}
