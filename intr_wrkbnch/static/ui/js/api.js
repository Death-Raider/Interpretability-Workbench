// HTTP helpers for the 3D UI. Everything the UI shows comes through here from the real server.

export async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  let j = null;
  try { j = await r.json(); } catch { /* non-JSON */ }
  if (!r.ok) throw Object.assign(new Error((j && (j.error || j.detail)) || `${r.status} ${r.statusText}`), {status: r.status});
  return j;
}

export const post = (url, body) => api(url, {method: 'POST', headers: {'Content-Type': 'application/json'},
                                             body: body === undefined ? undefined : JSON.stringify(body)});
export const del = url => api(url, {method: 'DELETE'});

/** Tell the page a tool finished: the scene paints a result's data.patch_grid on the vision column's image plane, tints the vision blocks of a
 *  vision_layers result and lights the vision block a result is about (detail = {tool, res, inputs}). */
function announce(tool, res, inputs) {
  try { if (res && !res.error) window.dispatchEvent(new CustomEvent('wb:toolresult', {detail: {tool, res, inputs}})); } catch { /* never block a result */ }
  return res;
}

/** Run a tool. Short tools resolve with the result; long tools poll their job (onJob gets every job update)
 *  and resolve with the run's result once the job ends. Rejects with the tool's error message. */
export async function runTool(name, inputs, onJob = () => {}) {
  const r = await post(`/api/run/${name}`, inputs);
  if (!r.job) { if (r.error) throw Object.assign(new Error(r.error), {result: r}); return announce(name, r, inputs); }
  for (let fails = 0; ;) {
    let j;
    try { j = await api(`/api/jobs/${r.job}`); fails = 0; }
    catch (e) {                                        // one dropped request does not mean the job failed
      if (++fails >= 5) throw e;
      await new Promise(ok => setTimeout(ok, 1500)); continue;
    }
    onJob(j);
    if (j.status !== 'running') {
      const run = await api(`/api/runs/${j.run_id}`);
      const res = run.result || {};
      res.run_id ??= j.run_id;                          // the stored result does not carry it
      if (j.status !== 'done' || res.error) throw Object.assign(new Error(res.error || `job ${j.status}`), {result: res});
      return announce(name, res, inputs);
    }
    await new Promise(ok => setTimeout(ok, 800));
  }
}

export const cancelJob = id => post(`/api/jobs/${id}/cancel`);
export const toggleEdit = id => post(`/api/stack/${id}/toggle`);
export const removeEdit = id => del(`/api/stack/${id}`);
