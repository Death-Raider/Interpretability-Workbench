"""One picture from a prompt, on an image UNet or a text-to-image transformer (docs/PLAN_JOIN.md). Nothing here replaces the
run the 3D view shows. Video and image VAE models are not joined yet."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import diffusion as D
from . import dit, picture_acts, text_unet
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
           use_stack: bool = True, extra: list[Intervention] | None = None, progress=None, live=None) -> Shot:
    """The picture Text to image (or Denoise) makes at the same settings; None = the model's own."""
    with SESSION.lock:
        require()
        kw = dict(seed=seed, guidance=guidance, use_stack=use_stack, extra=extra, progress=progress, live=live)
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


def parse_region(text: str) -> tuple | None:
    """'rows,columns' such as '0-7,8-15' or '3,4' on the grid of the prediction (the latent); blank = the whole picture."""
    if not (text or "").strip():
        return None
    try:
        rows, cols = text.replace(" ", "").split(",")
        (r0, r1), (c0, c1) = ([int(v) for v in (x.split("-") * 2)[:2]] for x in (rows, cols))
    except ValueError:
        raise ValueError(f"region must be rows,columns such as 0-7,8-15, got {text!r}") from None
    return r0, r1, c0, c1


def region_mask(region: tuple | None, grid: tuple, of: tuple) -> torch.Tensor:
    """(places of `grid`,) bool: which places of a layer's grid touch `region`, given in rows and columns of the grid `of`."""
    if region is None:
        return torch.ones(grid[0] * grid[1], dtype=torch.bool)
    r0, r1, c0, c1 = region
    if not (0 <= r0 <= r1 < of[0] and 0 <= c0 <= c1 < of[1]):
        raise ValueError(f"region is outside the {of[0]}x{of[1]} grid of the prediction (rows 0-{of[0] - 1}, columns 0-{of[1] - 1})")

    def along(n: int, full: int, a: int, b: int) -> torch.Tensor:
        at = torch.arange(n) * full / n
        return (at < b + 1) & (at + full / n > a)
    return (along(grid[0], of[0], r0, r1)[:, None] & along(grid[1], of[1], c0, c1)[None]).flatten()


class Measure:
    """The change of the prediction (docs/PLAN_JOIN.md): sum |new - old|^2 / sum |old|^2 of what the model predicts at the
    recorded steps of one finished run, optionally over one region of the picture. One model call per step, on the latents
    the run had there. A prediction is (channels, h, w); a set of them is {step: prediction}."""

    def __init__(self, run, record=None, region: str = "", use_stack: bool = True):
        self.run, self.use_stack = run, use_stack
        self.steps = picture_acts.record_steps(record, len(run.timesteps))
        self.grid = tuple(run.xs[0].shape[-2:])
        self.region = parse_region(region)
        self.mask = region_mask(self.region, self.grid, self.grid).reshape(self.grid)
        self.base = self.predict()

    def at(self, step: int, pairs=(), extra=None, run=None) -> tuple[dict, torch.Tensor]:
        """One call: ({(layer, site): activation}, prediction). run: another run's prompt on its latents."""
        got = at_step(run or self.run, step, list(pairs), self.use_stack, extra, out=True)
        v = got.pop("noise")[0]
        if SESSION.kind == "dit":
            v = v[-self.grid[0] * self.grid[1]:].T.reshape(-1, *self.grid)
        return got, v

    def predict(self, extra=None, run=None) -> dict:
        return {s: self.at(s, extra=extra, run=run)[1] for s in self.steps}

    def parts(self, new: torch.Tensor, old: torch.Tensor) -> tuple[float, float]:
        """(sum |new - old|^2, sum |old|^2) of one step, inside the region."""
        return float(((new - old)[:, self.mask] ** 2).sum()), float((old[:, self.mask] ** 2).sum())

    def change(self, new: dict, old: dict | None = None) -> float:
        got = [self.parts(v, (old or self.base)[s]) for s, v in new.items()]
        return sum(n for n, _ in got) / max(sum(d for _, d in got), 1e-12)

    def __call__(self, extra: list[Intervention]) -> float:
        return self.change(self.predict(extra))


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
