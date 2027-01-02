"""Vision-encoder activations for SAEs, transcoders and their feature viewers (vision-language models).

The "tokens" of a vision site are image PATCHES. They are collected by running only the vision tower (or, for proj_out, the
tower + projector) on each picture's pixel_values: no language model forward pass, so it is fast. Site names are the
Stack's: vis_resid_pre | vis_attn_out | vis_mlp_in | vis_mlp_out | vis_resid_post | vis_mlp_neurons |
vis_attn_heads (layer = vision block index, 0..len(SESSION.vision_layers)-1) and proj_out (the projector's output, layer ignored).

  collect()        pictures -> (N patches, S sources, d) float16 plus (picture index, patch index) of every row
  panel_figure()   top examples of a feature as a row of pictures with the activating patch outlined and the feature's
                   activation over the picture's patches drawn half-transparent on top
"""
from __future__ import annotations

import base64
import io
import math
from pathlib import Path

import torch

from .hooks import STACK
from .session import SESSION

# where each vision site sits inside a block (the same order as the text sites)
VIS_ORDER = {"vis_resid_pre": 0, "vis_attn_out": 2, "vis_mlp_in": 3, "vis_mlp_out": 4, "vis_resid_post": 5}
TC_SITES = tuple(VIS_ORDER)          # sites a vision transcoder can read from / write to
BATCH_PATCHES = 8192                 # Gemma 4 / Qwen-VL: most patches in one batch of pictures
TILED = ("this vision tower cuts pictures into several tiles (anyres): vision SAEs and transcoders need one patch grid "
         "per picture")


def is_vision_site(site: str) -> bool:
    return site in SESSION.VIS_SITES or site in SESSION.PROJ_SITES


def check_layer(site: str, layer: int) -> int:
    """Validate a block index for a vision site (proj_out has one projector: layer 0) and return it."""
    if not SESSION.is_vlm:
        raise ValueError(f"site {site!r} needs a vision-language model (e.g. LLaVA): load one first")
    if site in SESSION.PROJ_SITES:
        return 0
    n = len(SESSION.vision_layers)
    if not 0 <= layer < n:
        raise ValueError(f"vision block {layer} out of range 0..{n - 1} (the vision encoder has {n} blocks)")
    return int(layer)


def norm_outliers(norms):
    """numpy (T,) per-patch norms -> bool mask of the massive-norm outlier patches (norm > 4x the median)."""
    import numpy as np
    med = float(np.median(norms)) or 1.0
    return norms > 4 * med


def token_of_patch(idx: int, grid: tuple[int, int], pgrid: tuple[int, int], T: int, Tp: int) -> int:
    """Image token (0..Tp-1, row-major over pgrid) that vision patch idx (row-major over grid, T patches) falls in."""
    R, C = grid
    r, c = divmod(idx, C)
    if (R, C) == tuple(pgrid) or T == Tp:
        return min(idx, Tp - 1)
    if pgrid[0] == 1 or R == 1:
        return min(Tp - 1, idx * Tp // T)
    return min(pgrid[0] - 1, r * pgrid[0] // R) * pgrid[1] + min(pgrid[1] - 1, c * pgrid[1] // C)


def site_order(layer: int, site: str) -> tuple[int, int]:
    return (int(layer), VIS_ORDER.get(site, 5))


def load_image(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def _processor():
    p = SESSION.processor
    return getattr(p, "image_processor", p)


def patch_grids(out) -> list[tuple[int, int]] | None:
    """(patch rows, patch cols) of every picture in an image-processor output that holds FLATTENED patches (Gemma 4:
    image_position_ids, x = column, y = row, -1 = padding; Qwen-VL: image_grid_thw); None for ordinary (C, H, W) pixels."""
    thw = out.get("image_grid_thw")
    if thw is not None:
        return [(int(h), int(w)) for _, h, w in thw]
    pos = out.get("image_position_ids")
    if pos is None or pos.dim() != 3:
        return None
    real = [p[(p != -1).all(-1)] for p in pos]
    return [(int(p[:, 1].max()) + 1, int(p[:, 0].max()) + 1) for p in real]


def patch_grid(out) -> tuple[int, int] | None:
    """patch_grids() of the first picture."""
    g = patch_grids(out)
    return g[0] if g else None


def encode(images) -> dict:
    """Pictures -> {"kw": the vision model's inputs (cpu), "grids": (rows, cols) per picture for towers that take flattened
    patches (Gemma 4, Qwen-VL), None for fixed-size towers}."""
    out = _processor()(images=list(images), return_tensors="pt")
    grids = patch_grids(out)
    if grids is None and out["pixel_values"].dim() != 4:
        raise ValueError(TILED)
    keys = ("pixel_values", "image_position_ids", "image_grid_thw") if grids else ("pixel_values",)
    return {"kw": {k: out[k] for k in keys if k in out}, "grids": grids}


def _patch_budget() -> int:
    """Patches per batch: BATCH_PATCHES, or one picture at a time when the model leaves under 1.5 GB of the GPU free (a bigger
    batch would only push more into system memory; no slower on Qwen3-VL-2B with 4 GB)."""
    if not str(SESSION.device).startswith("cuda"):
        return BATCH_PATCHES
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return BATCH_PATCHES if free > 1.5e9 else 1


def encoded_batches(files, batch: int = 8):
    """files = iterable of (name, path) -> encode()d batches of `batch` pictures. Gemma 4 / Qwen-VL pictures can be large, so
    their batches also hold at most _patch_budget() patches (a single bigger picture goes alone)."""
    held, n, budget = [], 0, _patch_budget()
    for _, path in files:
        e = encode([load_image(path)])
        pv = e["kw"]["pixel_values"]
        if e["grids"] is None:
            if len(pv) != 1:                  # multi-tile anyres: rows would no longer be pictures
                raise ValueError(TILED)
            size = 0
        else:
            size = pv.shape[0] * pv.shape[1] if pv.dim() == 3 else pv.shape[0]
        if held and (len(held) >= batch or n + size > budget):
            yield _join(held)
            held, n = [], 0
        held.append(e)
        n += size
    if held:
        yield _join(held)


def _join(encs: list[dict]) -> dict:
    return {"kw": {k: torch.cat([e["kw"][k] for e in encs]) for k in encs[0]["kw"]},
            "grids": None if encs[0]["grids"] is None else [g for e in encs for g in e["grids"]]}


def _patch_px() -> int:
    ps = patch_dims()[0] or getattr(_processor(), "patch_size", None)
    return int(ps)


def patched_view(img, out=None):
    """For patchified encoders (Gemma 4, Qwen-VL): the picture resized to exactly (patch rows, patch cols) * patch size, so
    patch grids and heatmaps lie on it. None for every other processor (or if it cannot be worked out)."""
    try:
        from PIL import Image
        out = out if out is not None else _processor()(images=[img], return_tensors="pt")
        g = patch_grid(out)
        if g is None:
            return None
        ps = _patch_px()
        return img.convert("RGB").resize((g[1] * ps, g[0] * ps), Image.BICUBIC)
    except Exception:
        return None


@torch.no_grad()
def capture(enc: dict, keys: list[tuple[int, str]], extra=None, use_stack: bool = False) -> dict:
    """One encode()d batch -> {key: the vectors of each picture}. Fixed-size towers: exactly run(), a (B, T, d) tensor.
    Gemma 4 / Qwen-VL: a list of (T_i, d) tensors holding only the real patches, row-major over that picture's grid (at
    proj_out: over its merged / soft-token grid)."""
    kw = {k: v.to(SESSION.device, SESSION.dtype) if v.is_floating_point() else v.to(SESSION.device) for k, v in enc["kw"].items()}
    grids = enc["grids"]
    if grids is None:
        return run(kw["pixel_values"], keys, extra=extra, use_stack=use_stack)
    with STACK.run(use_stack=use_stack, extra=extra or [], capture=keys) as cap:
        SESSION.model.get_image_features(**kw)
    A = {k: torch.cat(v) for k, v in cap.items()}
    if "image_position_ids" not in enc["kw"]:
        return _qwen_raster(A, enc["kw"]["image_grid_thw"], grids)
    # Gemma 4: blocks see (B, max_patches, d) with padding; the projector gets the soft tokens of all pictures in one row
    real = (enc["kw"]["image_position_ids"] != -1).all(-1)
    soft = [h * w // int(SESSION.vision_cfg.pooling_kernel_size) ** 2 for h, w in grids]
    return {k: (list(v[0].split(soft)) if k[1] in SESSION.PROJ_SITES else [v[i][real[i]] for i in range(len(grids))])
            for k, v in A.items()}


@torch.no_grad()
def run_active(keys: list[tuple[int, str]], use_stack: bool = False) -> tuple[dict, tuple[int, int] | None]:
    """The ACTIVE image through the vision tower (+ projector). -> ({key: (T, d) float cpu}, vision patch grid or None).
    Fixed-size towers: exactly run() (CLS dropped, grid None). Patchified ones (Gemma 4, Qwen-VL): only the real patches,
    in row-major order over the returned grid; proj_out is row-major over SESSION.image_grid()."""
    active = SESSION._image_enc()
    extra = active[0] if active else {}
    grids = patch_grids(extra)
    enc = {"kw": {k: extra[k] for k in ("pixel_values", "image_position_ids", "image_grid_thw") if k in extra},
           "grids": grids} if grids else encode([SESSION.image])
    cap = capture(enc, keys, use_stack=use_stack)
    return {k: v[0] for k, v in cap.items()}, (grids[0] if grids else None)


def _strongest(x: torch.Tensor) -> torch.Tensor:
    """(T, d) -> (d,): each column's entry with the largest |value|, sign kept."""
    return x.gather(0, x.abs().argmax(0, keepdim=True))[0]


@torch.no_grad()
def unit_run(sites: list[tuple[int, str]], full: set, use_stack: bool = True) -> dict:
    """The ACTIVE image through the vision tower + projector ONCE, reading unit sites (vis_mlp_neurons / vis_attn_heads) as they pass.
    -> {"R": {key: (d,) float, the signed largest over the real patches, for every key of `sites`}, "A": {key: (patches, d) float16,
    patches in picture order r*C+c, only for keys in `full`, and always (0, "proj_out") over its own merged grid}, "proj": (d,) float,
    "proj_pos": as "pos", for the projector's output, "grid": (R, C) or None, "pos": (patches,) =
    the place of patch r*C+c in the blocks' own sequence (what a Stack edit's `positions` counts)}."""
    active = SESSION._image_enc()
    extra = active[0] if active else {}
    grids = patch_grids(extra)
    enc = {"kw": {k: extra[k] for k in ("pixel_values", "image_position_ids", "image_grid_thw") if k in extra},
           "grids": grids} if grids else encode([SESSION.image])
    kw = {k: v.to(SESSION.device, SESSION.dtype) if v.is_floating_point() else v.to(SESSION.device) for k, v in enc["kw"].items()}
    A, R, st = {}, {}, {"pos": None}
    if grids and "image_position_ids" in enc["kw"]:          # Gemma 4: padded, the real patches are the ones with a position
        st["pos"] = (enc["kw"]["image_position_ids"][0] != -1).all(-1).nonzero()[:, 0]
    elif grids:                                              # Qwen-VL: merge-unit (and window) order
        n = grids[0][0] * grids[0][1]
        order = _qwen_raster({(0, "seq"): torch.arange(n, dtype=torch.float32)[:, None]}, enc["kw"]["image_grid_thw"][:1], grids[:1])
        st["pos"] = order[(0, "seq")][0][:, 0].long()

    def tap(key):
        def fn(h):
            x = h if h.dim() == 2 else h[0]                  # Qwen-VL's blocks are unbatched
            if st["pos"] is None:                            # fixed-size tower: drop a leading CLS vector
                cls = int(_patches(x[None]).shape[1] != len(x))
                st["pos"] = torch.arange(cls, len(x))
            x = x[st["pos"].to(x.device)].float().clamp(-65000, 65000)
            if key in full:
                A[key] = x.half().cpu()
            R[key] = _strongest(x).cpu()
        return fn

    def proj(h):
        x = h.float()
        x = x.reshape(-1, x.shape[-1]).clamp(-65000, 65000)
        if grids and "image_grid_thw" in enc["kw"]:          # Qwen2.5 shuffles the merged patches into windows: put them back
            o = _qwen_raster({(0, "proj_out"): torch.arange(len(x), dtype=torch.float32)[:, None]}, enc["kw"]["image_grid_thw"][:1], grids[:1])
            st["proj_pos"] = o[(0, "proj_out")][0][:, 0].long()
        else:
            st["proj_pos"] = torch.arange(len(x))
        A[(0, "proj_out")] = x[st["proj_pos"].to(x.device)].half().cpu()
        st["proj"] = _strongest(x).cpu()

    with STACK.run(use_stack=use_stack, capture=[(*k, tap(k)) for k in sites] + [(0, "proj_out", proj)]):
        if grids:
            SESSION.model.get_image_features(**kw)
        else:
            SESSION.model.get_image_features(pixel_values=kw["pixel_values"])
    return {"A": A, "R": R, "proj": st.get("proj"), "proj_pos": st.get("proj_pos"), "grid": grids[0] if grids else None, "pos": st["pos"]}


def _qwen_raster(A: dict, thw, grids: list[tuple[int, int]]) -> dict:
    """Qwen-VL concatenates all pictures into one sequence, merge-unit by merge-unit (ms x ms patches each), and Qwen2.5
    additionally shuffles the units into attention windows. Undo both and split: row i*cols+j of a picture is its patch (i, j)."""
    import sys
    vt, cfg = SESSION.vision_tower, SESSION.vision_cfg
    ms = int(getattr(cfg, "spatial_merge_size", 1) or 1)
    sizes = [h * w // (ms * ms) for h, w in grids]
    order = None
    window = getattr(vt, "window_size", None)
    find = getattr(sys.modules[type(vt).__module__], "get_vision_window_index", None)
    if window and find:
        order = find(thw.to(SESSION.device), ms, window, vt.patch_size, kwargs={})[0].cpu()
    out = {}
    for k, a in A.items():
        d = a.shape[-1]
        u = a.reshape(sum(sizes), -1, d)
        if order is not None:
            v = torch.empty_like(u)
            v[order] = u
            u = v
        pics = u.split(sizes)
        if k[1] not in SESSION.PROJ_SITES:
            pics = [p.reshape(h // ms, w // ms, ms, ms, d).permute(0, 2, 1, 3, 4) for p, (h, w) in zip(pics, grids)]
        out[k] = [p.reshape(-1, d) for p in pics]
    return out


def grid_of(n: int) -> tuple[int, int] | None:
    g = math.isqrt(n)
    return (g, g) if g * g == n else None


def _patches(h: torch.Tensor) -> torch.Tensor:
    """(B, T, d): drop a leading CLS vector (CLIP: 1 + g*g tokens)."""
    t = h.shape[1]
    if math.isqrt(t) ** 2 != t and math.isqrt(t - 1) ** 2 == t - 1:
        return h[:, 1:]
    return h


@torch.no_grad()
def run(pv: torch.Tensor, keys: list[tuple[int, str]], extra=None, use_stack: bool = False) -> dict:
    """Run the vision tower (and the projector when a key is proj_out) on a batch of pixel values.
    -> {key: (B, n_patches, d) float cpu}. `extra` = interventions applied during the run (e.g. a transcoder replacing a block's MLP)."""
    with STACK.run(use_stack=use_stack, extra=extra or [], capture=keys) as cap:
        if any(s in SESSION.PROJ_SITES for _, s in keys):
            SESSION.model.get_image_features(pixel_values=pv)
        else:
            SESSION.vision_tower(pixel_values=pv)
    return {k: _patches(torch.cat(v)) for k, v in cap.items()}


@torch.no_grad()
def collect(files: list[tuple[str, Path]], sources: list[tuple[int, str]], max_patches: int = 10 ** 9, per_image: int = 0,
            outlier_x: float = float("inf"), batch: int = 8, ctx=None, seed: int = 0):
    """files = [(name, path)]. sources = [(layer, site)].
    -> X (N, S, d) float16 cpu, refs (N, 2) int32 (picture index, row-major patch index),
    info {grid, grids, n_images, n_patches, dropped_outliers}. grids = (rows, cols) of every collected picture for Gemma 4 /
    Qwen-VL (None for fixed-size towers); grid = the grid all pictures share, None when they differ.
    per_image > 0 keeps that many random patches per picture; patches with a norm > outlier_x * the median in ANY source are dropped."""
    SESSION.require()
    for L, s in sources:
        check_layer(s, L)
    if not files:
        raise ValueError("the image dataset is empty")
    keys = list(dict.fromkeys(sources))
    g = torch.Generator().manual_seed(seed)
    cols: list[list] = [[] for _ in sources]
    refs, grid, grids, n_img, used = [], None, [], 0, 0
    it = ctx.progress(files, total=len(files), desc="collect patches") if ctx else files
    for enc in encoded_batches(it, batch):
        got = capture(enc, keys)
        for j in range(len(got[keys[0]])):
            T = {got[k][j].shape[0] for k in keys}
            if len(T) != 1:
                raise ValueError(f"the sources have different patch counts {sorted(T)}: pick sites of one patch grid")
            T = T.pop()
            keep = per_image
            if enc["grids"] is None:
                grid = grid or grid_of(T)
                if not per_image and T * len(files) > max_patches:      # spread the patch budget over all pictures, not just the first ones
                    keep = per_image = max(1, max_patches // len(files))
            else:
                h, w = enc["grids"][j]
                m = math.isqrt(h * w // T)                              # > 1 at proj_out: the merged grid
                grids.append((h // m, w // m))
                if not per_image:                                       # sizes differ: what small pictures leave goes to the later ones
                    keep = max(1, (max_patches - used) // (len(files) - n_img))
            sel = torch.arange(T) if not keep or keep >= T else torch.randperm(T, generator=g)[:keep].sort().values
            for si, (L, s) in enumerate(sources):
                cols[si].append(got[(L, s)][j][sel].clamp(-65000, 65000).half())
            refs.append(torch.stack([torch.full((len(sel),), n_img, dtype=torch.int32), sel.to(torch.int32)], 1))
            n_img += 1
            used += len(sel)
        if used >= max_patches:
            break
    X = torch.stack([torch.cat(c) for c in cols], 1)[:max_patches]
    R = torch.cat(refs)[:max_patches]
    dropped = 0
    if math.isfinite(outlier_x):
        norms = X.float().norm(dim=-1)
        keep = (norms <= outlier_x * norms.median(0).values).all(1)
        dropped = int((~keep).sum())
        X, R = X[keep], R[keep]
    if grids:
        grid = grids[0] if len(set(grids)) == 1 else None
    return X, R, {"grid": grid, "grids": grids or None, "n_images": n_img, "n_patches": int(len(X)), "dropped_outliers": dropped}


def grid_text(info: dict) -> str:
    """'patch grid (27, 27)', or the shapes when the pictures differ."""
    if info["grid"] or not info.get("grids"):
        return f"patch grid {info['grid']}"
    shapes = sorted(set(info["grids"]))
    return f"patch grids differ per picture: {', '.join(f'{r}x{c}' for r, c in shapes[:4])}{' ...' if len(shapes) > 4 else ''}"


# ---------------------------------------------------------------- figures
def _thumb(img, side: int = 256) -> str:
    im = img.copy()
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def patch_dims() -> tuple[int | None, int | None]:
    """(patch size in pixels, input image side in pixels) of the vision encoder, None where the config does not say."""
    c = SESSION.vision_cfg if SESSION.model is not None else None
    ps, sz = getattr(c, "patch_size", None), getattr(c, "image_size", None)
    ps = ps[0] if isinstance(ps, (list, tuple)) else ps
    sz = sz[0] if isinstance(sz, (list, tuple)) else sz
    return (int(ps) if ps else None), (int(sz) if sz else None)


def caption(grid: tuple[int, int]) -> str:
    """'patch = 14 px of the 384 px input, grid 27x27' for the figure subtitle."""
    ps, sz = patch_dims()
    g = f"grid {grid[0]}\u00d7{grid[1]}"
    return f"patch = {ps} px of the {sz} px input, {g}" if ps and sz else f"patch size unknown, {g}"


def _crops() -> bool:
    """True when the processor centre-crops (CLIP: the patch grid covers the central square of the picture), False when it
    stretches the whole picture onto the grid (SigLIP)."""
    try:
        return bool(getattr(_processor(), "do_center_crop", False))
    except Exception:
        return False


def encoder_view(img):
    """The picture as the vision encoder receives it (processor-resized / cropped), as a PIL image: the patch grid lies on exactly this."""
    try:
        import numpy as np
        from PIL import Image
        ip = _processor()
        out = ip(images=img, return_tensors="pt")
        view = patched_view(img, out)
        if view is not None:                            # Gemma 4 / Qwen-VL: pixel_values are flattened patches, not a picture
            return view
        px = out["pixel_values"]
        while px.dim() > 3:
            px = px[0]                                  # first tile of a multi-tile (anyres) batch
        a = px.float().numpy().transpose(1, 2, 0) * np.array(ip.image_std) + np.array(ip.image_mean)
        return Image.fromarray((a.clip(0, 1) * 255).astype("uint8"))
    except Exception:                                   # unusual processor / text model: the plain picture is a fine stand-in
        return img


def _own_patch_px(site: str) -> int | None:
    """Pixels per patch of the resized picture on a Gemma 4 / Qwen-VL grid (proj_out: one merged / soft token)."""
    ps = patch_dims()[0]
    c = SESSION.vision_cfg if ps and site in SESSION.PROJ_SITES else None
    m = getattr(c, "spatial_merge_size", None) or getattr(c, "pooling_kernel_size", None) or 1
    return ps * int(m) if ps else None


def patch_show(dataset: str, grid: tuple[int, int], image_col: int, row_col: int, col_col: int, grids: dict | None = None,
               site: str = "") -> dict:
    """Hint for the UI's per-row "show" box on a result table: which column holds the picture name (of `dataset`), which hold the
    patch row / column, and the patch geometry for the caption. Stored on the table dict as table["patch_show"].
    grids = {picture name: (rows, cols)} for Gemma 4 / Qwen-VL, where every picture has its own grid."""
    ps, sz = patch_dims()
    hint = {"dataset": dataset, "grid": [int(grid[0]), int(grid[1])], "patch_px": ps, "image_px": sz,
            "image_col": image_col, "row_col": row_col, "col_col": col_col}
    if grids:
        hint.update(grids={n: [int(r), int(c)] for n, (r, c) in grids.items()}, patch_px=_own_patch_px(site), image_px=None)
    return hint


# activation colour: transparent-ish at 0 (a collected patch where the feature is silent), then purple -> pink -> orange -> yellow
_HEAT = [[0, "rgba(255,255,255,0.06)"], [0.02, "rgba(120,20,160,0.35)"], [0.35, "rgba(220,40,120,0.60)"],
         [0.7, "rgba(255,140,50,0.75)"], [1, "rgba(255,235,120,0.85)"]]


def panel_figure(items: list[dict], grid: tuple[int, int], title: str, per_row: int = 5, site: str = "",
                 sub: str | None = None) -> dict:
    """items = [{img (PIL), name, r, c, act, heat (rows x cols nested list, None where unknown) | None, grid (own grid) | absent}] -> a Plotly figure with
    one panel per example: the picture at its own aspect ratio, the feature's activation on the patches that were collected (nothing
    is drawn on patches that were not), a faint patch grid, and the strongest patch outlined. The subtitle gives the patch size.
    sub: the subtitle of a figure over generated pictures, whose grid covers the whole picture."""
    n = len(items)
    pr = min(per_row, max(n, 1))
    nrow = math.ceil(n / pr)
    gap = 0.012
    w, h = (1 - gap * (pr - 1)) / pr, (1 - 0.12 * (nrow - 1)) / nrow
    data, shapes, images, notes, lay = [], [], [], [], {}
    hi = max([it["act"] for it in items] + [1e-9])
    crop = sub is None and _crops()
    for i, it in enumerate(items):
        rows_n, cols_n = it.get("grid") or grid
        gx, gy = [], []                                          # faint patch-boundary lines, one trace per panel
        for k in range(cols_n + 1):
            gx += [k - .5, k - .5, None]; gy += [-.5, rows_n - .5, None]
        for k in range(rows_n + 1):
            gx += [-.5, cols_n - .5, None]; gy += [k - .5, k - .5, None]
        ax = "" if i == 0 else str(i + 1)
        rr, cc = divmod(i, pr)
        x0, y1 = cc * (w + gap), 1 - rr * (h + 0.12)
        iw, ih = it["img"].size
        if crop:                                                 # the grid covers the central square of the original picture
            side = min(iw, ih)
            wu, hu = iw / (side / cols_n), ih / (side / rows_n)
        else:                                                    # the whole picture is squeezed onto the grid
            wu, hu = cols_n, rows_n
        xlo, ylo = -.5 - (wu - cols_n) / 2, -.5 - (hu - rows_n) / 2
        lay["xaxis" + ax] = {"domain": [x0, x0 + w], "anchor": "y" + ax, "range": [xlo, xlo + wu], "visible": False,
                             "scaleanchor": "y" + ax, "scaleratio": 1, "constrain": "domain"}
        lay["yaxis" + ax] = {"domain": [y1 - h * 0.86, y1], "anchor": "x" + ax, "range": [ylo + hu, ylo], "visible": False,
                             "constrain": "domain", "constraintoward": "top"}
        images.append({"source": _thumb(it["img"]), "xref": "x" + ax, "yref": "y" + ax, "x": xlo, "y": ylo, "sizex": wu, "sizey": hu,
                       "xanchor": "left", "yanchor": "top", "sizing": "stretch", "layer": "below", "opacity": 1})
        if it.get("heat") is not None:
            data.append({"type": "heatmap", "z": it["heat"], "xaxis": "x" + ax, "yaxis": "y" + ax, "colorscale": _HEAT, "zmin": 0,
                         "zmax": hi, "showscale": False, "hovertemplate": "patch (%{y}, %{x})<br>%{z:.3f}<extra></extra>"})
        if rows_n * cols_n <= 1600:
            data.append({"type": "scatter", "mode": "lines", "x": gx, "y": gy, "xaxis": "x" + ax, "yaxis": "y" + ax, "hoverinfo": "skip",
                         "line": {"color": "rgba(255,255,255,0.16)", "width": 0.5}, "showlegend": False})
        shapes.append({"type": "rect", "xref": "x" + ax, "yref": "y" + ax, "x0": it["c"] - .5, "x1": it["c"] + .5, "y0": it["r"] - .5,
                       "y1": it["r"] + .5, "line": {"color": "#00e5ff", "width": 2.5}})
        notes.append({"xref": f"x{ax} domain", "yref": f"y{ax} domain", "x": .5, "y": -.02, "yanchor": "top", "showarrow": False,
                      "text": f"{it['name'][:24]}<br>({it['r']},{it['c']}) act {it['act']:.2f}", "font": {"size": 10}})
    own = sorted({tuple(it["grid"]) for it in items if it.get("grid")})
    if sub is not None:
        pass
    elif own:
        px = _own_patch_px(site)
        sub = (f"patch = {px} px of the resized picture, " if px else "") + \
              (f"grid {own[0][0]}\u00d7{own[0][1]}" if len(own) == 1 else "grid differs per picture")
    else:
        sub = caption(grid)
    lay.update({"title": {"text": f"{title}<br><sup>{sub}</sup>"}, "images": images, "shapes": shapes, "annotations": notes,
                "height": 190 + nrow * 250, "showlegend": False, "margin": {"l": 10, "r": 10, "t": 74, "b": 10}})
    return {"data": data, "layout": lay}


def feature_items(z: torch.Tensor, refs: torch.Tensor, grid: tuple[int, int], files: list[tuple[str, Path]], k: int = 5,
                  grids: list | None = None) -> list[dict]:
    """The k pictures where a feature fires hardest (one patch per picture). z (N,) = its activation on every collected patch,
    refs (N, 2) = (picture index, patch index) of each row, files[i] = (name, path), grids[i] = picture i's own grid (Gemma 4 / Qwen-VL). -> items for panel_figure()."""
    items, seen = [], set()
    for row in z.argsort(descending=True).tolist():
        a = float(z[row])
        if a <= 0 or len(items) >= k:
            break
        i, pidx = int(refs[row, 0]), int(refs[row, 1])
        if i in seen:
            continue
        seen.add(i)
        rows_n, cols_n = grids[i] if grids else grid
        sel = (refs[:, 0] == i).nonzero().squeeze(-1)
        heat = [[None] * cols_n for _ in range(rows_n)]
        for rr, pp in zip(sel.tolist(), refs[sel, 1].tolist()):
            heat[pp // cols_n][pp % cols_n] = round(float(z[rr]), 4)
        name, path = files[i]
        items.append({"img": load_image(path), "name": name, "r": pidx // cols_n, "c": pidx % cols_n, "act": a, "heat": heat, "image_idx": i,
                      **({"grid": (rows_n, cols_n)} if grids else {})})
    return items
