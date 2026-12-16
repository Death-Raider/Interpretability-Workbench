// Small shared UI helpers (escape, toasts, in-page confirm). Import from here, never from main.js.
export const $ = id => document.getElementById(id);
export const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));

export function toast(msg, kind = '') {
  const el = document.createElement('div');
  if (kind === 'err') kind = 'error';
  el.className = `toast ${kind}`; el.textContent = msg;
  $('toasts').append(el); setTimeout(() => el.remove(), kind === 'error' ? 7000 : 3500);
}

/** In-page confirmation. Resolves true/false. Never uses window.confirm. */
export function confirmDialog(title, body, okLabel = 'Confirm', danger = true) {
  return new Promise(done => {
    const back = document.createElement('div');
    back.className = 'dialog-back';
    back.innerHTML = `<div class="dialog" role="alertdialog" aria-modal="true" aria-labelledby="dlg-t">
      <h3 id="dlg-t" style="margin:0 0 8px">${esc(title)}</h3><div class="muted">${esc(body)}</div>
      <div class="row"><button data-a="no">Cancel</button><button data-a="yes" class="${danger ? 'danger' : 'primary'}">${esc(okLabel)}</button></div></div>`;
    const close = v => { back.remove(); done(v); };
    back.addEventListener('click', e => { if (e.target === back) close(false); const a = e.target.dataset?.a; if (a) close(a === 'yes'); });
    back.addEventListener('keydown', e => { if (e.key === 'Escape') close(false); });
    document.body.append(back); back.querySelector('[data-a=no]').focus();
  });
}

