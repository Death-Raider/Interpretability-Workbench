"""Image UNets (diffusers UNet2DModel): the list of units the workbench calls layers, and a seeded denoising loop that runs
under the Stack. See docs/PLAN_1.2.md. diffusers is imported only when a UNet is used."""
from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass

import numpy as np
import torch

from .hooks import STACK, Intervention
from .session import SESSION

DOWN_BLOCKS = ("DownBlock2D", "AttnDownBlock2D", "ResnetDownsampleBlock2D")
UP_BLOCKS = ("UpBlock2D", "AttnUpBlock2D", "ResnetUpsampleBlock2D")


class Unit(torch.nn.Module):
    """One "layer" of a UNet. Its children (resnet / attn / sampler, in that order) ARE the model's own modules, so
    named_parameters() gives the live weights. It is never called: hooks go on the children."""

    def __init__(self, parts: dict, meta: dict):
        super().__init__()
        self.paths = {k: path for k, (path, _) in parts.items()}      # child name -> path in the model
        for k, (_, mod) in parts.items():
            setattr(self, k, mod)
        self.meta = meta

    @property
    def first(self) -> torch.nn.Module:
        return next(self.children())

    @property
    def last(self) -> torch.nn.Module:
        return list(self.children())[-1]

    @property
    def attn_proj(self) -> torch.nn.Module:
        """The attention's output projection (Qwen-Image's image VAE calls it proj)."""
        return self.attn.to_out[0] if hasattr(self.attn, "to_out") else self.attn.proj


def sample_hw(model) -> tuple[int, int]:
    s = model.config.sample_size or 32
    return (int(s), int(s)) if isinstance(s, int) else (int(s[0]), int(s[1]))


def build_units(model) -> tuple[list[Unit], list[dict]]:
    """(units in execution order, skips [{"from": -1 | unit, "to": unit, "channels"}]). Shapes are measured with one call."""
    if model.class_embedding is not None:
        raise ValueError("this UNet is class-conditional; only unconditional UNets are supported (conditioning is planned for 1.4)")
    bad = [type(b).__name__ for b in model.down_blocks if type(b).__name__ not in DOWN_BLOCKS]
    bad += [type(b).__name__ for b in model.up_blocks if type(b).__name__ not in UP_BLOCKS]
    if model.mid_block is not None and type(model.mid_block).__name__ != "UNetMidBlock2D":
        bad.append(type(model.mid_block).__name__)
    if bad:
        raise ValueError(f"unsupported UNet block type(s): {', '.join(sorted(set(bad)))}. Supported: "
                         f"{', '.join(DOWN_BLOCKS + UP_BLOCKS)}")
    units: list[Unit] = []
    sources = [-1]                       # the skip stack, filled and emptied exactly as UNet2DModel.forward does
    links: list[tuple[int, int]] = []

    def add(label, stage, level, type_, parts):
        units.append(Unit(parts, {"label": label, "stage": stage, "level": level, "type": type_}))
        return len(units) - 1

    def resnet_unit(label, stage, level, path, resnet, attn_path=None, attn=None):
        parts = {"resnet": (path, resnet)}
        if attn is not None:
            parts["attn"] = (attn_path, attn)
        return add(label, stage, level, "res+attn" if attn is not None else "res", parts)

    n_down = len(model.down_blocks)
    for i, blk in enumerate(model.down_blocks):
        attns = getattr(blk, "attentions", None)
        for j, r in enumerate(blk.resnets):
            sources.append(resnet_unit(f"D{i}.{j}", "down", i, f"down_blocks.{i}.resnets.{j}", r,
                                       f"down_blocks.{i}.attentions.{j}", attns[j] if attns is not None else None))
        for k, d in enumerate(blk.downsamplers or []):
            sources.append(add(f"D{i} down", "down", i, "down", {"sampler": (f"down_blocks.{i}.downsamplers.{k}", d)}))
    mid = model.mid_block
    if mid is not None:
        attns = getattr(mid, "attentions", [])
        for j, r in enumerate(mid.resnets):
            resnet_unit(f"M.{j}", "mid", n_down - 1, f"mid_block.resnets.{j}", r,
                        f"mid_block.attentions.{j}", attns[j] if j < len(attns) else None)
    for i, blk in enumerate(model.up_blocks):
        attns = getattr(blk, "attentions", None)
        level = len(model.up_blocks) - 1 - i
        for j, r in enumerate(blk.resnets):
            to = resnet_unit(f"U{i}.{j}", "up", level, f"up_blocks.{i}.resnets.{j}", r,
                             f"up_blocks.{i}.attentions.{j}", attns[j] if attns is not None else None)
            links.append((sources.pop(), to))
        for k, d in enumerate(blk.upsamplers or []):
            add(f"U{i} up", "up", level, "up", {"sampler": (f"up_blocks.{i}.upsamplers.{k}", d)})
    _measure(model, units)
    skips = []
    skip_ch = {}
    for src, to in links:
        ch = model.conv_in.out_channels if src < 0 else units[src].meta["ch_out"]
        skips.append({"from": src, "to": to, "channels": ch})
        skip_ch[to] = ch
    for i, u in enumerate(units):
        m = u.meta
        attn = getattr(u, "attn", None)
        m["skip_ch"] = skip_ch.get(i, 0)
        m["heads"] = int(attn.heads) if attn is not None else None
        sites = ["block_in", "block_out"]
        if hasattr(u, "resnet"):
            sites += ["res_out", "res_neurons"]
        if attn is not None:
            sites += ["attn_out", "attn_heads"]
        if m["skip_ch"]:
            sites.append("skip_in")
        m["sites"] = sites
    return units, skips


@torch.no_grad()
def _measure(model, units: list[Unit]):
    """Fill res / res_in / ch_in / ch_out (and hw, hw_in) from the real shapes of one call."""
    handles = []
    for u in units:
        def pre(mod, args, m=u.meta):
            m["ch_in"], m["hw_in"] = args[0].shape[1], tuple(args[0].shape[2:])

        def post(mod, args, out, m=u.meta):
            m["ch_out"], m["hw"] = out.shape[1], tuple(out.shape[2:])
        handles += [u.first.register_forward_pre_hook(pre), u.last.register_forward_hook(post)]
    try:
        p = next(model.parameters())
        model(torch.zeros(1, model.config.in_channels, *sample_hw(model), device=p.device, dtype=p.dtype), 0)
    finally:
        for h in handles:
            h.remove()
    for u in units:
        u.meta["res"], u.meta["res_in"] = u.meta["hw"][0], u.meta["hw_in"][0]


# ---------------------------------------------------------------- sampling
@dataclass
class Run:                      # everything on CPU, float32
    seed: int
    n: int
    scheduler: str
    use_stack: bool
    timesteps: list[int]        # S entries
    xs: torch.Tensor            # (S+1, n, C, H, W): xs[0] = the noise, xs[s+1] = after step s
    x0s: torch.Tensor           # (S, n, C, H, W): the clean picture predicted at step s
    stack_key: str = ""         # the Stack it was made with


LAST: Run | None = None
VERSION = 0                     # bumped whenever LAST changes (clients key their image caches on it)


def reset():
    """A model was loaded or unloaded."""
    global LAST, VERSION
    LAST = None
    VERSION += 1


def _stack_key() -> str:
    return str([i.describe() for i in STACK.stack if i.enabled])


def _require():
    SESSION.require()
    if SESSION.kind != "unet":
        raise ValueError("this needs an image UNet; the loaded model is a language model")


def _scheduler(name: str):
    from diffusers import DDIMScheduler, DDPMScheduler
    classes = {"ddim": DDIMScheduler, "ddpm": DDPMScheduler}
    if name not in classes:
        raise ValueError(f"scheduler must be ddim or ddpm, got {name!r}")
    return classes[name].from_config(SESSION.scheduler_config or {})


@torch.no_grad()
def sample(seed: int = 0, steps: int = 20, n: int = 1, scheduler: str = "ddim", use_stack: bool = True,
           extra: list[Intervention] | None = None, progress=None, keep: bool = False) -> Run:
    """A seeded denoising run. With an empty Stack it equals diffusers' DDIMPipeline / DDPMPipeline at the same seed.
    progress(iterable, total=, desc=) must return an iterable over the same items (Ctx.progress does)."""
    global LAST, VERSION
    with SESSION.lock:
        _require()
        unet, sched = SESSION.model, _scheduler(scheduler)
        if not 1 <= steps <= sched.config.num_train_timesteps:
            raise ValueError(f"steps must be 1..{sched.config.num_train_timesteps}, got {steps}")
        key = _stack_key()
        gen = torch.Generator("cpu").manual_seed(int(seed))
        x = torch.randn((n, unet.config.in_channels, *sample_hw(unet)), generator=gen, dtype=SESSION.dtype).to(SESSION.device)
        sched.set_timesteps(steps)
        timesteps = [int(t) for t in sched.timesteps]
        xs, x0s = [x.float().cpu()], []
        todo = range(len(timesteps))
        if progress is not None:
            todo = progress(todo, total=len(timesteps), desc="denoising")
        act = SESSION.ACT
        try:
            for s in todo:
                act.update(step=s, n_steps=len(timesteps))
                t = sched.timesteps[s]
                with STACK.run(use_stack=use_stack, extra=extra, step=s):
                    eps = unet(x, t).sample
                more = {"eta": 0.0} if scheduler == "ddim" else {}
                out = sched.step(eps, t, x, generator=gen, **more)
                x = out.prev_sample
                xs.append(x.float().cpu())
                x0s.append(out.pred_original_sample.float().cpu())
        finally:
            act.pop("step", None)
            act.pop("n_steps", None)
        run = Run(int(seed), int(n), scheduler, bool(use_stack), timesteps, torch.stack(xs), torch.stack(x0s), key)
        if keep:
            LAST = run
            VERSION += 1
        return run


@torch.no_grad()
def features(step: int, pairs: list[tuple[int, str]], use_stack: bool = True, i: int = 0) -> dict:
    """One model call on LAST.xs[step] (picture i), captured after the edits: {(unit, site): (C, H, W)}."""
    with SESSION.lock:
        _require()
        run = LAST if LAST is not None else sample(keep=True)
        if not 0 <= step < len(run.timesteps):
            raise ValueError(f"step {step} out of range 0..{len(run.timesteps) - 1}")
        if not 0 <= i < run.n:
            raise ValueError(f"image {i} out of range 0..{run.n - 1}")
        pairs = [(int(l), s) for l, s in pairs]
        for l, s in pairs:
            SESSION.module_for(l, s)                    # a clear error before anything runs
        x = run.xs[step][i:i + 1].to(SESSION.device, SESSION.dtype)
        with STACK.run(use_stack=use_stack, step=step, capture=pairs) as cap:
            SESSION.model(x, run.timesteps[step])
        out = {}
        for l, s in pairs:
            h = cap[(l, s)][0][0]
            if h.dim() == 2:                            # attention: (H*W, C)
                h = h.T.reshape(h.shape[1], *SESSION.layers[l].meta["hw"])
            out[(l, s)] = h
        return out


def state() -> dict:
    r = LAST
    if r is None:
        return {"has_run": False, "seed": None, "n": 0, "scheduler": None, "n_steps": 0, "timesteps": [], "use_stack": True,
                "stale": False, "version": VERSION}
    return {"has_run": True, "seed": r.seed, "n": r.n, "scheduler": r.scheduler, "n_steps": len(r.timesteps),
            "timesteps": r.timesteps, "use_stack": r.use_stack, "stale": r.use_stack and r.stack_key != _stack_key(),
            "version": VERSION}


# ---------------------------------------------------------------- pictures
def to_uint8(x) -> np.ndarray:
    """(C, H, W) or (n, C, H, W) in [-1, 1] -> (H, W, 3) or (n, H, W, 3) uint8; one channel comes out grey."""
    x = x.detach().float().cpu() if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float32)
    x = x.movedim(-3, -1)
    x = x.expand(*x.shape[:-1], 3) if x.shape[-1] == 1 else x[..., :3]
    return ((x / 2 + 0.5).clamp(0, 1).numpy() * 255).round().astype(np.uint8)


def png_bytes(img: np.ndarray) -> bytes:
    from PIL import Image
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img[..., 0]
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


def png_b64(img: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(img)).decode()
