// The picture part of the vision blocks' neuron view (outview.js): the image as the vision encoder sees it and, beside it or on top of it, ONE unit's value at every
// patch in the neuron grid's orange / blue, clipped at p99. Hovering reads a patch, clicking picks it; the picked patch gets a white frame, the strongest a green one.
import {decodeF32, colorKey} from './viewkit.js';

let onTop = false;                                             // the map drawn over the picture, kept from one window to the next

/** onPick(r, c): a patch was clicked. -> {el, show(map | null, picked [r, c] | null, image version, message)} */
export function patchPic(onPick) {
  const el = document.createElement('div'); el.className = 'vp';
  el.innerHTML = `<label class="vp-ck"><input type="checkbox"> map on top of the picture</label>
    <div class="vp-pics"><div class="vp-box vp-a"><img alt="the picture as the vision encoder sees it"></div><div class="vp-box vp-b"><canvas class="vp-cv" role="img"></canvas></div></div>
    <div class="vk-key"></div><div class="vp-read muted" aria-live="polite"></div><div class="vp-best"></div>`;
  const q = s => el.querySelector(s), ck = q('input'), img = q('img'), a = q('.vp-a'), b = q('.vp-b'), cv = q('canvas'), key = q('.vk-key'), read = q('.vp-read'), best = q('.vp-best');
  let M = null, vals = null, picked = null, ver = null;
  const num = v => +(+v).toPrecision(3);

  function draw() {
    (onTop ? a : b).append(cv); b.hidden = onTop;
    cv.hidden = !M;
    if (!M) return;
    const [R, C] = M.grid, k = Math.max(4, Math.floor(512 / Math.max(R, C))), p = M.p99 || Math.abs(M.max) || 1, x = cv.getContext('2d');
    cv.width = C * k; cv.height = R * k;
    if (onTop) { x.fillStyle = 'rgba(12,13,16,.6)'; x.fillRect(0, 0, cv.width, cv.height); }      // the picture dimmed: on a bright one the map was hard to read
    for (let i = 0; i < R * C; i++) {
      const v = vals[i], t = Math.sqrt(Math.min(1, Math.abs(v) / p)), [r, g, bl] = v >= 0 ? [90, 215, 255] : [255, 165, 70];
      x.fillStyle = onTop ? `rgba(${r},${g},${bl},${(.85 * t).toFixed(3)})` : `rgb(${24 + (r - 24) * t | 0},${26 + (g - 26) * t | 0},${32 + (bl - 32) * t | 0})`;
      x.fillRect((i % C) * k, Math.floor(i / C) * k, k, k);
    }
    const frame = ([r, c], col) => {                           // fine grids: the frame keeps a readable size, centred on the patch
      const s = Math.max(k, 14), l = Math.max(0, Math.min(C * k - s, (c + .5) * k - s / 2)), t = Math.max(0, Math.min(R * k - s, (r + .5) * k - s / 2));
      x.lineWidth = 5; x.strokeStyle = 'rgba(0,0,0,.8)'; x.strokeRect(l + 2.5, t + 2.5, s - 5, s - 5);
      x.lineWidth = 2; x.strokeStyle = col; x.strokeRect(l + 2.5, t + 2.5, s - 5, s - 5);
    };
    frame(M.argmax, '#9fd27a');
    if (picked && picked[0] < R && picked[1] < C) frame(picked, '#fff');
  }

  const patchAt = e => {                                       // the patch under the pointer, on the map or (same frame) on the picture
    if (!M) return null;
    const box = e.currentTarget.getBoundingClientRect(), [R, C] = M.grid, r = Math.floor((e.clientY - box.top) / box.height * R), c = Math.floor((e.clientX - box.left) / box.width * C);
    return r >= 0 && c >= 0 && r < R && c < C ? [r, c] : null;
  };
  for (const t of [cv, img]) {
    t.addEventListener('pointermove', e => { const at = patchAt(e); if (at) read.textContent = `patch (${at[0]},${at[1]}) = ${num(vals[at[0] * M.grid[1] + at[1]])}`; });
    t.addEventListener('pointerleave', () => { read.textContent = M ? 'hover for a patch\'s value · click to pick the patch' : ''; });
    t.addEventListener('click', e => { const at = patchAt(e); if (at) onPick(...at); });
  }
  img.onload = () => { b.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`; };
  ck.onchange = () => { onTop = ck.checked; draw(); };

  return {el, show(map, at, version, message) {
    ck.checked = onTop;
    if (version !== ver) { ver = version; img.src = `/api/model/image?maxpx=512&v=${version}`; }
    M = map; picked = at; vals = map ? (map.vals ??= decodeF32(map.b64, map.grid[0] * map.grid[1])) : null;
    draw();
    key.innerHTML = M ? colorKey(`−${num(M.p99)}`, `+${num(M.p99)}`, Math.abs(M.max) > M.p99 ? `clipped, max ${num(M.max)}` : '') : '';
    read.textContent = M ? 'hover for a patch\'s value · click to pick the patch' : message || 'reading the map…';
    best.textContent = M ? `strongest at patch (${M.argmax[0]},${M.argmax[1]}): ${num(M.max)} (green frame) · above half of that on ${(100 * M.share).toFixed(M.share < .1 ? 1 : 0)}% of the patches` : '';
  }};
}
