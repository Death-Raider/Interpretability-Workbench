"""Activations of image models for SAEs and steering: text-guided and unconditional UNets, text-to-image transformers.
See docs/PLAN_JOIN.md. A row is one place of the picture (row, column) at one denoising step of one prompt.

They are read while the picture is being made (the `tap` of the denoising loops): the call with the prompt only, picture
tokens only."""
from __future__ import annotations

import math

import torch

from . import diffusion as D
from . import dit
from .session import SESSION

RECORDED = 4                # steps kept when `record` is not given


def is_picture_model() -> bool:
    return SESSION.kind in ("unet", "dit")


def require():
    SESSION.require()
    if SESSION.kind == "dit" and SESSION._dit["family"].video:
        raise ValueError("this does not work on video models yet: load an image UNet or a text-to-image transformer")
    if SESSION.kind == "image_vae":
        raise ValueError("this does not work on an image VAE yet: load an image UNet or a text-to-image transformer")
    if not is_picture_model():
        raise ValueError("this needs an image UNet or a text-to-image transformer; the loaded model is a language model")


def check_point(layer: int, site: str) -> tuple[int, str]:
    """(layer, the site's own name) of the loaded model; a clear error when it has no such point."""
    require()
    if not 0 <= int(layer) < SESSION.n_layers:
        raise ValueError(f"layer {layer} out of range 0..{SESSION.n_layers - 1}")
    SESSION.module_for(int(layer), site)
    return int(layer), SESSION.canon_site(site)


def check_sae(sae, layer: int, site: str, name: str = "SAE"):
    """An SAE can only be used where it was trained."""
    at = int(sae.cfg["layer"]), SESSION.canon_site(sae.cfg["site"])
    if (int(layer), SESSION.canon_site(site)) != at:
        raise ValueError(f"{name} was trained at layer {at[0]} {at[1]}, not layer {layer} {site}")
    width = SESSION.site_dim(at[1], at[0])
    if sae.cfg["d_in"] != width:
        raise ValueError(f"{name} reads {sae.cfg['d_in']} numbers but layer {at[0]} {at[1]} of the loaded model has {width}")


def record_steps(record, n: int) -> list[int]:
    """The steps to keep of a run of n steps; None = RECORDED steps spread over it."""
    if record is None:
        return sorted({int((i + .5) * n / RECORDED) for i in range(RECORDED)}) if n > RECORDED else list(range(n))
    record = sorted({int(s) for s in record})
    if not record or record[0] < 0 or record[-1] >= n:
        raise ValueError(f"record must be steps 0..{n - 1} of this {n}-step run, got {record}")
    return record


def _grid(h: torch.Tensor, layer: int, grid: tuple | None) -> tuple[torch.Tensor, tuple[int, int]]:
    """A captured activation -> (places, d) and its (rows, columns). grid: of a DiT's picture tokens, which come last."""
    if SESSION.kind == "dit":
        return h[0, -math.prod(grid):], grid
    h = h[0]
    if h.dim() == 3:                                    # a feature map (C, H, W)
        return h.flatten(1).T, tuple(h.shape[1:])
    hw = tuple(SESSION.layers[layer].meta["hw"])        # attention: (H*W, C)
    if hw[0] * hw[1] != len(h):                         # a text UNet run at another size (always square)
        hw = (math.isqrt(len(h)),) * 2
    return h, hw


def collect(prompts, pairs, *, steps=None, size=None, guidance=None, seed=0, record=None, per_picture=0, use_stack=False,
            ctx=None, apart=False):
    """Make one picture per prompt (prompt i with seed + i) and keep what `pairs` = [(layer, site)] hold at the recorded steps.

    -> (X, refs, info). X (rows, len(pairs), d) float16 CPU; refs (rows, 3) int32 = picture, step, flat place.
    info = {grid (h, w), pictures [uint8 H x W x 3], prompts, seeds, timesteps, recorded [steps]}.
    per_picture: random places kept per picture and step, 0 = all. A UNet without a prompt takes empty prompts.
    apart: X is a list of (rows, d) tensors, one per pair, whose widths may differ (the grid may not)."""
    require()
    prompts = [str(p) for p in prompts]
    if not prompts:
        raise ValueError("no prompts")
    unet = SESSION.kind == "unet"
    if unet and not SESSION.is_text and any(p.strip() for p in prompts):
        raise ValueError("the loaded UNet takes no prompt: give empty prompts, one per picture")
    with SESSION.lock:
        pairs = [check_point(l, s) for l, s in pairs]
        steps = int(steps or (20 if unet else dit.family().steps))
        keep = record_steps(record, steps)
        gen = torch.Generator().manual_seed(int(seed))
        rows, refs, pictures, seeds, grid, timesteps = [], [], [], [], None, []
        todo = ctx.progress(range(len(prompts)), total=len(prompts), desc="pictures") if ctx else range(len(prompts))
        for i in todo:
            def read(step, cap, i=i):
                nonlocal grid
                got = [_grid(cap[p][-1], p[0], tokens) for p in pairs]
                grids, widths = {g for _, g in got}, {a.shape[1] for a, _ in got}
                if len(grids) != 1 or (len(widths) != 1 and not apart) or (grid and grid not in grids):
                    each = "; ".join(f"layer {l} {s}: grid {g[0]}x{g[1]}, width {a.shape[1]}" for (l, s), (a, g) in zip(pairs, got))
                    raise ValueError(f"the sites differ in grid or width and cannot be joined ({each}): pick sites of one shape")
                grid = grids.pop()
                n = math.prod(grid)
                sel = torch.arange(n) if not per_picture or per_picture >= n else \
                    torch.randperm(n, generator=gen)[:per_picture].sort().values
                rows.append([a[sel].clamp(-65000, 65000).half() for a, _ in got])
                refs.append(torch.stack([torch.full_like(sel, i), torch.full_like(sel, step), sel], 1).int())

            s, side = int(seed) + i, int(size or 256)
            tokens = None if unet else (side // dit.PATCH,) * 2
            tap = (pairs, set(keep), read)
            if unet:
                run = D.sample(seed=s, steps=steps, use_stack=use_stack, tap=tap,
                               **({"prompt": prompts[i], "guidance": guidance, "size": size} if SESSION.is_text else {}))
                latent = run.xs[-1].to(SESSION.device, SESSION.dtype)
                with torch.no_grad():
                    picture = D.pictures(latent, use_stack=use_stack)[0]
            else:
                run = dit.sample(prompts[i], size=side, steps=steps, guidance=guidance, seed=s, use_stack=use_stack, tap=tap)
                picture = dit.decode(run.xs[-1], use_stack=use_stack)
            pictures.append(D.to_uint8(picture))
            seeds.append(s)
            timesteps = run.timesteps
    info = {"grid": grid, "pictures": pictures, "prompts": prompts, "seeds": seeds, "timesteps": list(timesteps),
            "recorded": keep}
    X = [torch.cat(c) for c in zip(*rows)]
    return (X if apart else torch.stack(X, 1)), torch.cat(refs), info
