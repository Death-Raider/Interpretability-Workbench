// Boot + shell: top bar, rail collapse, transport buttons, toasts, confirm dialog, polling.
// Scene, rails and inspectors live in their own modules; they talk only through store.js.
import {cancelJob, toggleEdit} from './api.js';
import {store, loadStatic, loadArtifacts, poll} from './store.js';
import {initScene} from './scene.js';
import {initUnet} from './unet.js';
import {initImgVae} from './imgvae.js';
import {initDit} from './dit.js';
import {initModelFile, modelTitle, fileFacts} from './modelfile.js';
import {initPanels} from './panels.js';
import {initQueue} from './queue.js';
import {initInspector, runFocused} from './inspector.js';

import {$, esc, toast, confirmDialog} from './ui.js';

function topBar() {
  const m = store.state.model;
  const b = $('model-name');
  b.textContent = m?.loaded ? modelTitle(m) : 'no model loaded';
  b.title = m?.loaded ? `${m.source}\n(click to open the model inspector)` : '';
  b.classList.toggle('loaded', !!m?.loaded);
  $('status-line').title = m?.kind === 'file' ? fileFacts(m).join(' · ') : '';
  $('status-line').textContent = !m?.loaded ? '' : m.kind === 'file' ? fileFacts(m).join(' · ') : m.kind === 'unet' ? `${m.n_layers} units · ${[m.sample_size].flat()[0]}x${[m.sample_size].flat().at(-1)} · ${m.device} · ${m.dtype}`
    : m.kind === 'dit' ? `text to ${m.video ? 'video' : 'image'} · ${m.n_layers} blocks · d ${m.d_model}${m.blocks_on_gpu == null ? '' : ` · ${m.blocks_on_gpu} on the GPU`} · ${m.device} · ${m.dtype}`
    : m.kind === 'image_vae' ? `image VAE · ${m.n_layers} blocks · ${m.latent_channels} latent channels · ${m.device} · ${m.dtype}`
    : `${m.n_layers} layers · d ${m.d_model} · ${m.device} · ${m.dtype}`;
  const running = store.state.jobs.filter(j => j.status === 'running').length;
  $('btn-stop').disabled = !running;
  $('btn-stop').title = running ? `Cancel ${running} running job(s)` : 'No running jobs';
  const paused = store.state.paused.length > 0;
  $('btn-pause').setAttribute('aria-pressed', String(paused));
  $('btn-pause').title = paused ? `Resume ${store.state.paused.length} paused edit(s)` : 'Pause all enabled stack edits';
  $('btn-pause').disabled = !paused && !store.state.stack.some(i => i.enabled);
}

async function pauseResume() {
  const st = store.state;
  try {
    if (st.paused.length) {               // resume exactly the edits we paused (if they still exist and are off)
      for (const id of st.paused) { const iv = st.stack.find(i => i.id === id); if (iv && !iv.enabled) await toggleEdit(id); }
      store.set('paused', []); toast('Stack edits resumed', 'ok');
    } else {
      const on = st.stack.filter(i => i.enabled).map(i => i.id);
      for (const id of on) await toggleEdit(id);
      store.set('paused', on); toast(`${on.length} stack edit(s) paused`);
    }
  } catch (e) { toast(e.message, 'error'); }
  await poll();
}

async function stopAll() {
  const running = store.state.jobs.filter(j => j.status === 'running');
  if (!running.length) return;
  if (!await confirmDialog('Cancel running jobs?', `${running.length} job(s) will be cancelled. Partial results are not saved.`, 'Cancel jobs')) return;
  await Promise.all(running.map(j => cancelJob(j.id).catch(e => toast(e.message, 'error'))));
  toast('Cancel requested'); poll();
}

const phone = matchMedia('(max-width: 760px)');   // see css/mobile.css: the rails are drawers there

function collapse(side) {
  const app = $('app');
  app.classList.toggle(`${side}-collapsed`);
  const on = app.classList.contains(`${side}-collapsed`);
  const label = `${on ? 'Expand' : 'Collapse'} ${side === 'left' ? 'live state' : 'library'}`;
  $(`toggle-${side}`).setAttribute('aria-label', label);
  $(`toggle-${side}`).title = `${label} (Ctrl+${side === 'left' ? '[' : ']'})`;
  store.emit('layout', null);
  const other = side === 'left' ? 'right' : 'left';          // one drawer at a time on a phone
  if (phone.matches && !on && !app.classList.contains(`${other}-collapsed`)) collapse(other);
}

function closeDrawers() {
  if (!phone.matches) return;
  for (const side of ['left', 'right']) if (!$('app').classList.contains(`${side}-collapsed`)) collapse(side);
}

async function boot() {
  $('toggle-left').onclick = () => collapse('left');
  $('toggle-right').onclick = () => collapse('right');
  $('model-name').onclick = () => store.select('model');
  $('btn-run').onclick = () => runFocused();
  $('btn-pause').onclick = pauseResume;
  $('btn-stop').onclick = stopAll;
  // the wheel scrolls the form; without this it would also change the number in the focused box
  document.addEventListener('wheel', e => { if (e.target === document.activeElement && e.target.type === 'number') e.target.blur(); }, {capture: true, passive: true});
  document.addEventListener('keydown', e => {
    if (e.ctrlKey && e.key === '[') { e.preventDefault(); collapse('left'); }
    if (e.ctrlKey && e.key === ']') { e.preventDefault(); collapse('right'); }
    if (e.ctrlKey && e.key === 'Enter') { e.preventDefault(); runFocused(); }
  });
  ['model', 'jobs', 'stack', 'paused'].forEach(ev => store.on(ev, topBar));
  store.on('offline', msg => { $('status-line').textContent = `server unreachable: ${msg}`; });

  initImgVae($('scene')); initUnet($('scene')); initDit($('scene')); initScene($('scene')); initModelFile($('scene')); initQueue();      // image VAE first: it leaves before a UNet view takes the buttons; both are shown before the text scene re-frames
  initPanels($('left'), $('right'));
  initInspector($('inspectors'));
  await Promise.all([loadStatic(), loadArtifacts()]);
  await poll();
  closeDrawers();                                            // a phone starts on the model
  store.on('selection', closeDrawers); store.on('openTool', closeDrawers);
  $('scene').addEventListener('pointerdown', closeDrawers);
  const tick = async () => { try { await poll(); } finally { setTimeout(tick, 2500); } };   // never two polls at once
  setTimeout(tick, 2500);
}

boot().catch(e => { document.body.insertAdjacentHTML('afterbegin', `<p class="err" style="padding:12px">UI failed to start: ${esc(e.message)}</p>`); });
