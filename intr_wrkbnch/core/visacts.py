"""Vision-encoder activations for SAEs, transcoders and their feature viewers (vision-language models).

The "tokens" of a vision site are image PATCHES. They are collected by running only the vision tower (or, for proj_out, the
tower + projector) on each picture's pixel_values: no language model forward pass, so it is fast. Site names are the
Stack's: vis_resid_pre | vis_attn_out | vis_mlp_in | vis_mlp_out | vis_resid_post | vis_mlp_neurons (layer = vision block
index, 0..len(SESSION.vision_layers)-1) and proj_out (the projector's output, layer ignored).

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


def site_order(layer: int, site: str) -> tuple[int, int]:
    return (int(layer), VIS_ORDER.get(site, 5))


def load_image(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def _processor():
    p = SESSION.processor
    return getattr(p, "image_processor", p)


def pixel_values(images) -> torch.Tensor:
    out = _processor()(images=list(images), return_tensors="pt")
    if "image_grid_thw" in out or out["pixel_values"].dim() != 4:
        raise ValueError("this vision tower takes tiled / variable-size pictures (Qwen-VL, anyres): vision SAEs and transcoders "
                         "support plain fixed-size towers such as LLaVA's CLIP / SigLIP for now")
    return out["pixel_values"].to(SESSION.device, SESSION.dtype)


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
    -> X (N, S, d) float16 cpu, refs (N, 2) int32 (picture index, patch index), info {grid, n_images, n_patches, dropped_outliers}.
    per_image > 0 keeps that many random patches per picture; patches with a norm > outlier_x * the median in ANY source are dropped."""
    SESSION.require()
    for L, s in sources:
        check_layer(s, L)
    if not files:
        raise ValueError("the image dataset is empty")
    keys = list(dict.fromkeys(sources))
    g = torch.Generator().manual_seed(seed)
    cols: list[list] = [[] for _ in sources]
    refs, grid, n_img = [], None, 0
    batches = range(0, len(files), batch)
    it = ctx.progress(batches, total=len(batches), desc="collect patches") if ctx else batches
    for b in it:
        imgs = [load_image(p) for _, p in files[b:b + batch]]
        got = run(pixel_values(imgs), keys)
        T = {h.shape[1] for h in got.values()}
        if len(T) != 1:
            raise ValueError(f"the sources have different patch counts {sorted(T)}: pick sites of one patch grid")
        T = T.pop()
        grid = grid or grid_of(T)
        if not per_image and T * len(files) > max_patches:      # spread the patch budget over all pictures, not just the first ones
            per_image = max(1, max_patches // len(files))
        for j in range(len(imgs)):
            sel = torch.arange(T) if not per_image or per_image >= T else torch.randperm(T, generator=g)[:per_image].sort().values
            for si, (L, s) in enumerate(sources):
                cols[si].append(got[(L, s)][j, sel].clamp(-65000, 65000).half())
            refs.append(torch.stack([torch.full((len(sel),), b + j, dtype=torch.int32), sel.to(torch.int32)], 1))
        n_img = b + len(imgs)
        if sum(len(r) for r in refs) >= max_patches:
            break
    X = torch.stack([torch.cat(c) for c in cols], 1)[:max_patches]
    R = torch.cat(refs)[:max_patches]
    dropped = 0
    if math.isfinite(outlier_x):
        norms = X.float().norm(dim=-1)
        keep = (norms <= outlier_x * norms.median(0).values).all(1)
        dropped = int((~keep).sum())
        X, R = X[keep], R[keep]
    return X, R, {"grid": grid, "n_images": n_img, "n_patches": int(len(X)), "dropped_outliers": dropped}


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
        px = ip(images=img, return_tensors="pt")["pixel_values"]
        while px.dim() > 3:
            px = px[0]
        a = px.float().numpy().transpose(1, 2, 0) * np.array(ip.image_std) + np.array(ip.image_mean)
        return Image.fromarray((a.clip(0, 1) * 255).astype("uint8"))
    except Exception:                                   # unusual processor / text model: the plain picture is a fine stand-in
        return img


def patch_show(dataset: str, grid: tuple[int, int], image_col: int, row_col: int, col_col: int) -> dict:
    """Hint for the UI's per-row "show" box on a result table: which column holds the picture name (of `dataset`), which hold the
    patch row / column, and the patch geometry for the caption. Stored on the table dict as table["patch_show"]."""
    ps, sz = patch_dims()
    return {"dataset": dataset, "grid": [int(grid[0]), int(grid[1])], "patch_px": ps, "image_px": sz,
            "image_col": image_col, "row_col": row_col, "col_col": col_col}


# activation colour: transparent-ish at 0 (a collected patch where the feature is silent), then purple -> pink -> orange -> yellow
_HEAT = [[0, "rgba(255,255,255,0.06)"], [0.02, "rgba(120,20,160,0.35)"], [0.35, "rgba(220,40,120,0.60)"],
         [0.7, "rgba(255,140,50,0.75)"], [1, "rgba(255,235,120,0.85)"]]


def panel_figure(items: list[dict], grid: tuple[int, int], title: str, per_row: int = 5) -> dict:
    """items = [{img (PIL), name, r, c, act, heat (rows x cols nested list, None where unknown) | None}] -> a Plotly figure with
    one panel per example: the picture at its own aspect ratio, the feature's activation on the patches that were collected (nothing
    is drawn on patches that were not), a faint patch grid, and the strongest patch outlined. The subtitle gives the patch size."""
    rows_n, cols_n = grid
    n = len(items)
    pr = min(per_row, max(n, 1))
    nrow = math.ceil(n / pr)
    gap = 0.012
    w, h = (1 - gap * (pr - 1)) / pr, (1 - 0.12 * (nrow - 1)) / nrow
    data, shapes, images, notes, lay = [], [], [], [], {}
    hi = max([it["act"] for it in items] + [1e-9])
    crop = _crops()
    gx, gy = [], []                                              # faint patch-boundary lines, one trace per panel (same coordinates)
    for k in range(cols_n + 1):
        gx += [k - .5, k - .5, None]; gy += [-.5, rows_n - .5, None]
    for k in range(rows_n + 1):
        gx += [-.5, cols_n - .5, None]; gy += [k - .5, k - .5, None]
    for i, it in enumerate(items):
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
    lay.update({"title": {"text": f"{title}<br><sup>{caption(grid)}</sup>"}, "images": images, "shapes": shapes, "annotations": notes,
                "height": 190 + nrow * 250, "showlegend": False, "margin": {"l": 10, "r": 10, "t": 74, "b": 10}})
    return {"data": data, "layout": lay}


def feature_items(z: torch.Tensor, refs: torch.Tensor, grid: tuple[int, int], files: list[tuple[str, Path]], k: int = 5) -> list[dict]:
    """The k pictures where a feature fires hardest (one patch per picture). z (N,) = its activation on every collected patch,
    refs (N, 2) = (picture index, patch index) of each row, files[i] = (name, path). -> items for panel_figure()."""
    rows_n, cols_n = grid
    items, seen = [], set()
    for row in z.argsort(descending=True).tolist():
        a = float(z[row])
        if a <= 0 or len(items) >= k:
            break
        i, pidx = int(refs[row, 0]), int(refs[row, 1])
        if i in seen:
            continue
        seen.add(i)
        sel = (refs[:, 0] == i).nonzero().squeeze(-1)
        heat = [[None] * cols_n for _ in range(rows_n)]
        for rr, pp in zip(sel.tolist(), refs[sel, 1].tolist()):
            heat[pp // cols_n][pp % cols_n] = round(float(z[rr]), 4)
        name, path = files[i]
        items.append({"img": load_image(path), "name": name, "r": pidx // cols_n, "c": pidx % cols_n, "act": a, "heat": heat, "image_idx": i})
    return items
