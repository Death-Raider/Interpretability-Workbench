"""One picture from a prompt, on an image UNet or a text-to-image transformer (docs/PLAN_JOIN.md). Nothing here replaces the
run the 3D view shows. Video and image VAE models are not joined yet."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import diffusion as D
from . import dit, text_unet
from .hooks import STACK, Intervention
from .session import SESSION


@dataclass
class Shot:
    picture: np.ndarray             # (H, W, 3) uint8
    latent: torch.Tensor            # the finished latent (a UNet without a prompt: the picture itself)
    run: object                     # the diffusion.Run or dit.Run it came from


def require():
    SESSION.require()
    kind = SESSION.kind
    if kind == "unet" or kind == "dit" and not SESSION._dit["family"].video:
        return
    if kind == "dit":
        raise ValueError("this does not work on video models yet: load a text-to-image model or an image UNet")
    if kind == "image_vae":
        raise ValueError("this does not work on an image VAE yet: it makes no picture from a prompt")
    raise ValueError("this needs an image UNet or a text-to-image transformer")


def render(prompt: str, *, seed: int = 0, steps: int | None = None, size: int | None = None, guidance: float | None = None,
           use_stack: bool = True, extra: list[Intervention] | None = None, progress=None) -> Shot:
    """The picture Text to image (or Denoise) makes at the same settings; None = the model's own."""
    with SESSION.lock:
        require()
        kw = dict(seed=seed, guidance=guidance, use_stack=use_stack, extra=extra, progress=progress)
        if SESSION.kind == "unet":
            if steps is None:
                steps = text_unet.STEPS if SESSION.is_text else 20
            if not SESSION.is_text:                     # D.sample refuses a prompt: an empty one means none
                prompt = prompt or None
            run = D.sample(prompt=prompt, steps=steps, size=size, **kw)
            latent = run.xs[-1][0]
            image = (text_unet.decode(latent[None], use_stack, extra) if SESSION.is_text else latent[None])[0]
        else:
            run = dit.sample(prompt, steps=steps, **kw, **({} if size is None else {"size": size}))
            latent = run.xs[-1]
            image = dit.decode(latent, use_stack, extra).clamp(-1, 1)
        return Shot(D.to_uint8(image), latent, run)


@torch.no_grad()
def at_step(run, step: int, pairs: list[tuple[int, str]], use_stack: bool, extra: list[Intervention] | None = None,
            out: bool = False) -> dict:
    """The model call with the prompt again, as `run` made it at `step`: {(layer, site): tensor} after the edits.
    out: also "noise", what the model predicts."""
    with SESSION.lock:
        if SESSION.kind == "unet":
            x = run.xs[step].to(SESSION.device, SESSION.dtype)
        else:
            dit._place()
            x = run.xs[step].flatten(1).T[None].to(SESSION.device, dit.family().latent_dtype(SESSION.dtype))
        with STACK.run(use_stack=use_stack, extra=extra, step=step, capture=pairs) as cap:
            if SESSION.kind == "unet":
                v = D.call(run, x, run.timesteps[step])
            else:
                v = dit._call(x, torch.tensor(run.timesteps[step], dtype=torch.float32), run.emb, run.grid)
        return {**{p: cap[p][0] for p in pairs}, **({"noise": v.float().cpu()} if out else {})}


def change(a: np.ndarray, b: np.ndarray) -> float:
    """RMS difference of two uint8 pictures, on 0-1."""
    return float(np.sqrt(np.mean(((a.astype(np.float32) - b.astype(np.float32)) / 255) ** 2)))


def strip(shots: list, labels: list[str], title: str) -> dict:
    """A plot of pictures (Shots or uint8 arrays) side by side, each with its label below."""
    imgs = [s.picture if isinstance(s, Shot) else s for s in shots]
    h, w = imgs[0].shape[:2]
    gap = max(w // 64, 1)
    out = np.full((h, len(imgs) * (w + gap) - gap, 3), 255, np.uint8)
    for i, img in enumerate(imgs):
        out[:, i * (w + gap):i * (w + gap) + w] = img
    notes = [{"text": label, "x": i * (w + gap) + w / 2, "y": 0, "xref": "x", "yref": "paper", "yanchor": "top",
              "showarrow": False, "font": {"size": 11}} for i, label in enumerate(labels)]
    return {"data": [{"type": "image", "source": D.png_b64(out), "zsmooth": False, "hoverinfo": "x+y"}],
            "layout": {"title": {"text": title, "font": {"size": 13}}, "margin": {"l": 8, "r": 8, "t": 34, "b": 28},
                       "xaxis": {"visible": False, "constrain": "domain"}, "yaxis": {"visible": False, "constrain": "domain"},
                       "height": 320, "annotations": notes}}
