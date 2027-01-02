"""Image UNets (diffusers UNet2DModel, and Stable-Diffusion-1.x-style UNet2DConditionModel with core/text_unet.py): the list of
units the workbench calls layers, and a seeded denoising loop that runs under the Stack. See docs/PLAN_1.2.md. diffusers is
imported only when a UNet is used.

A text UNet's unit with attention holds a Transformer2DModel. Its sites attn_out / attn_heads (attn1, picture to picture),
cross_out (attn2, picture to prompt) and ff_out (what the feed-forward gives) are those of the LAST of its
transformer_blocks (SD 1.x has one per unit)."""
from __future__ import annotations

import base64
import io
import math
import time
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from . import lora as LR
from . import parts, text_unet
from .hooks import STACK, Intervention
from .session import SESSION

DOWN_BLOCKS = ("DownBlock2D", "AttnDownBlock2D", "ResnetDownsampleBlock2D")
UP_BLOCKS = ("UpBlock2D", "AttnUpBlock2D", "ResnetUpsampleBlock2D")
TEXT_DOWN_BLOCKS = ("DownBlock2D", "CrossAttnDownBlock2D")
TEXT_UP_BLOCKS = ("UpBlock2D", "CrossAttnUpBlock2D")
TEXT_MID_BLOCKS = ("UNetMidBlock2DCrossAttn", "UNetMidBlock2D")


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
    def block(self):
        """The transformer block that a text UNet's attention sites mean (the last one); None elsewhere."""
        blocks = getattr(getattr(self, "attn", None), "transformer_blocks", None)
        return None if blocks is None else blocks[-1]

    @property
    def attn_proj(self) -> torch.nn.Module:
        """The (self-)attention's output projection (Qwen-Image's image VAE calls it proj)."""
        if self.block is not None:
            return self.block.attn1.to_out[0]
        return self.attn.to_out[0] if hasattr(self.attn, "to_out") else self.attn.proj

    @property
    def all_attn_proj(self) -> torch.nn.Module:
        """What zeroing silences everything the attention part adds: a transformer's proj_out."""
        return self.attn_proj if self.block is None else self.attn.proj_out


def sample_hw(model) -> tuple[int, int]:
    s = model.config.sample_size or 32
    return (int(s), int(s)) if isinstance(s, int) else (int(s[0]), int(s[1]))


def build_units(model) -> tuple[list[Unit], list[dict]]:
    """(units in execution order, skips [{"from": -1 | unit, "to": unit, "channels"}]). Shapes are measured with one call."""
    text = takes_text(model)
    if model.class_embedding is not None:
        raise ValueError("this UNet is class-conditional, which is not supported")
    downs, ups, mids = (TEXT_DOWN_BLOCKS, TEXT_UP_BLOCKS, TEXT_MID_BLOCKS) if text else \
        (DOWN_BLOCKS, UP_BLOCKS, ("UNetMidBlock2D",))
    bad = [type(b).__name__ for b in model.down_blocks if type(b).__name__ not in downs]
    bad += [type(b).__name__ for b in model.up_blocks if type(b).__name__ not in ups]
    if model.mid_block is not None and type(model.mid_block).__name__ not in mids:
        bad.append(type(model.mid_block).__name__)
    if bad:
        raise ValueError(f"unsupported UNet block type(s): {', '.join(sorted(set(bad)))}. Supported: {', '.join(downs + ups)}")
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
        m["heads"] = None if attn is None else int((attn if u.block is None else u.block.attn1).heads)
        sites = ["block_in", "block_out"]
        if hasattr(u, "resnet"):
            sites += ["res_out", "res_neurons"]
        if attn is not None:
            sites += ["attn_out", "attn_heads"]
        if u.block is not None:
            sites += (["cross_out"] if u.block.attn2 is not None else []) + ["ff_out"]
        if m["skip_ch"]:
            sites.append("skip_in")
        m["sites"] = sites
    return units, skips


def takes_text(model) -> bool:
    return type(model).__name__ == "UNet2DConditionModel"


def dummy_text(model) -> dict:
    """The extra argument of a shape-measuring call: one zero prompt token for a text UNet, nothing otherwise."""
    if not takes_text(model):
        return {}
    p = next(model.parameters())
    return {"encoder_hidden_states": torch.zeros(1, 1, model.config.cross_attention_dim, device=p.device, dtype=p.dtype)}


@torch.no_grad()
def _measure(model, units: list[Unit]):
    """Fill res / res_in / ch_in / ch_out (and hw, hw_in) from the real shapes of one call."""
    handles = []
    for u in units:
        def pre(mod, args, m=u.meta):
            m["ch_in"], m["hw_in"] = args[0].shape[1], tuple(args[0].shape[2:])

        def post(mod, args, out, m=u.meta):
            out = out[0] if isinstance(out, tuple) else out
            m["ch_out"], m["hw"] = out.shape[1], tuple(out.shape[2:])
        handles += [u.first.register_forward_pre_hook(pre), u.last.register_forward_hook(post)]
    try:
        p = next(model.parameters())
        model(torch.zeros(1, model.config.in_channels, *sample_hw(model), device=p.device, dtype=p.dtype), 0, **dummy_text(model))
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
    # text UNets only (xs and x0s are then latents)
    prompt: str | None = None
    negative: str = ""
    guidance: float = 1.0
    size: int | None = None     # side of the square picture in pixels
    words: list = field(default_factory=list)       # the prompt's words
    spans: list = field(default_factory=list)       # each word's token positions
    emb: torch.Tensor | None = None                 # (1, T, width)
    neg: torch.Tensor | None = None                 # the negative prompt's, when guidance > 1
    edits: list = field(default_factory=list)       # the Stack items it was made with
    plain: torch.Tensor | None = None               # (n, C, H, W): the final latents without the Stack, when also made
    loras: tuple = ()                               # lora.effective_key() it was made with
    text_key: str = ""                              # parts.key("text") its embeddings were made with
    text_added: tuple | None = None                 # (tokens, (layers, tokens) RMS of what each encoder layer added)


LAST: Run | None = None
VERSION = 0                     # bumped whenever LAST changes (clients key their image caches on it)
_LORAS: tuple = ((), "")        # the LoRAs and VAE edits on when state() was last asked


def reset():
    """A model was loaded or unloaded."""
    global LAST, VERSION
    LAST = None
    VERSION += 1
    parts.reset()


def _stack_key() -> str:
    """What the latents depend on: VAE edits do not."""
    return str([i.describe() for i in STACK.stack if i.enabled and i.part != "vae"])


def _require():
    SESSION.require()
    if SESSION.kind != "unet":
        raise ValueError("this needs an image UNet; the loaded model is a language model")


def _scheduler(name: str):
    from diffusers import DDIMScheduler, DDPMScheduler
    classes = {"ddim": DDIMScheduler, "ddpm": DDPMScheduler}
    if name not in classes:
        raise ValueError(f"scheduler must be ddim or ddpm, got {name!r}")
    # as StableDiffusionPipeline corrects a text model's scheduler: latents must not be clipped
    more = {"clip_sample": False, "steps_offset": 1} if SESSION.is_text else {}
    return classes[name].from_config(SESSION.scheduler_config or {}, **more)


def native_size() -> int | None:
    """The side in pixels a text UNet was made for; None for an unconditional one."""
    return sample_hw(SESSION.model)[0] * SESSION._pipe.factor if SESSION.is_text else None


def call(run: Run, x: torch.Tensor, t, uncond: bool = False) -> torch.Tensor:
    """One call of the UNet with the run's prompt (or its negative prompt)."""
    if run.emb is None:
        return SESSION.model(x, t).sample
    emb = (run.neg if uncond else run.emb).to(x.device, x.dtype)
    return SESSION.model(x, t, encoder_hidden_states=emb.expand(len(x), -1, -1)).sample


def pictures(x: torch.Tensor, use_stack: bool = True) -> torch.Tensor:
    """(n, C, H, W) of a run -> (n, 3 or 1, H, W) pictures in [-1, 1]: a text UNet's latents go through the VAE."""
    return text_unet.decode(x, use_stack=use_stack) if SESSION.is_text else x


def _conditioning(prompt, negative, guidance, size, use_stack=True, extra=None) -> dict:
    """The text fields of a new run. Without a prompt, everything not given is the last run's."""
    last = LAST if prompt is None and LAST is not None else None
    if last is not None:
        prompt, negative = last.prompt, last.negative if negative is None else negative
        guidance = last.guidance if guidance is None else guidance
        size = last.size if size is None else size
    prompt = text_unet.PROMPT if prompt is None else prompt
    negative = negative or ""
    guidance = text_unet.GUIDANCE if guidance is None else float(guidance)
    size = native_size() if size is None else int(size)
    factor = SESSION._pipe.factor
    if size < factor or size % factor:
        raise ValueError(f"size must be a multiple of {factor}, got {size}")
    got = text_unet.encode([prompt] + ([negative] if guidance > 1 else []), use_stack, extra)
    emb, words, spans = got[0]
    return {"prompt": prompt, "negative": negative, "guidance": guidance, "size": size, "words": words, "spans": spans,
            "emb": emb, "neg": got[1][0] if guidance > 1 else None,
            "text_key": parts.key("text", use_stack, extra), "text_added": text_unet.added(prompt, use_stack, extra)}


@torch.no_grad()
def sample(seed: int = 0, steps: int = 20, n: int = 1, scheduler: str = "ddim", use_stack: bool = True,
           extra: list[Intervention] | None = None, progress=None, keep: bool = False, prompt: str | None = None,
           negative: str | None = None, guidance: float | None = None, size: int | None = None, tap: tuple | None = None,
           live=None) -> Run:
    """A seeded denoising run. With an empty Stack it equals diffusers' DDIMPipeline / DDPMPipeline at the same seed (a text
    UNet: StableDiffusionPipeline). prompt, negative, guidance, size: text UNets only, see _conditioning; above guidance 1
    every step calls the model twice and the Stack applies to both calls.
    tap = (pairs, steps, fn): at those steps fn(step, captured) is given what the call with the prompt held at pairs.
    live = fn(step, x): further edits of the call with the prompt, made from the latent that step starts from.
    progress(iterable, total=, desc=) must return an iterable over the same items (Ctx.progress does)."""
    global LAST, VERSION
    with SESSION.lock:
        _require()
        unet, sched = SESSION.model, _scheduler(scheduler)
        if not 1 <= steps <= sched.config.num_train_timesteps:
            raise ValueError(f"steps must be 1..{sched.config.num_train_timesteps}, got {steps}")
        key = _stack_key()
        gen = torch.Generator("cpu").manual_seed(int(seed))
        text, hw = {}, sample_hw(unet)
        if SESSION.is_text:
            text = _conditioning(prompt, negative, guidance, size, use_stack, extra)
            hw = (text["size"] // SESSION._pipe.factor,) * 2
        elif prompt is not None:
            raise ValueError("the loaded UNet takes no prompt")
        x = torch.randn((n, unet.config.in_channels, *hw), generator=gen, dtype=SESSION.dtype).to(SESSION.device)
        run = Run(int(seed), int(n), scheduler, bool(use_stack), [], None, None, key, **text)
        run.edits = [i.describe() for i in STACK.stack if i.enabled] if use_stack else []
        run.edits += [i.describe() for i in extra or []]
        run.loras = LR.effective_key()
        x = x * sched.init_noise_sigma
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
                read = tap is not None and s in tap[1]
                with STACK.run(use_stack=use_stack, extra=list(extra or []) + (live(s, x) if live else []), step=s,
                               capture=tap[0] if read else None) as cap:
                    eps = call(run, x, t)
                if read:
                    tap[2](s, cap)
                if run.neg is not None:
                    with STACK.run(use_stack=use_stack, extra=extra, step=s):
                        uncond = call(run, x, t, uncond=True)
                    eps = uncond + run.guidance * (eps - uncond)
                more = {"eta": 0.0} if scheduler == "ddim" else {}
                out = sched.step(eps, t, x, generator=gen, **more)
                x = out.prev_sample
                xs.append(x.float().cpu())
                x0s.append(out.pred_original_sample.float().cpu())
        finally:
            act.pop("step", None)
            act.pop("n_steps", None)
        run.timesteps, run.xs, run.x0s = timesteps, torch.stack(xs), torch.stack(x0s)
        if keep:
            LAST = run
            VERSION += 1
        return run


def _current(run: Run, use_stack: bool) -> Run:
    """The run with its prompts encoded as things are now: a LoRA or a text edit may have changed the encoder since."""
    if run.prompt is None or (run.loras == LR.effective_key() and run.text_key == parts.key("text", use_stack)):
        return run
    got = text_unet.encode([run.prompt] + ([run.negative] if run.neg is not None else []), use_stack)
    return replace(run, emb=got[0][0], neg=None if run.neg is None else got[1][0])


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
        run = _current(run, use_stack)
        x = run.xs[step][i:i + 1].to(SESSION.device, SESSION.dtype)
        with STACK.run(use_stack=use_stack, step=step, capture=pairs) as cap:
            call(run, x, run.timesteps[step])
        out = {}
        for l, s in pairs:
            h = cap[(l, s)][0][0]
            if h.dim() == 2:                            # attention: (H*W, C)
                hw = SESSION.layers[l].meta["hw"]
                if h.shape[0] != hw[0] * hw[1]:         # a text UNet run at another size (always square)
                    hw = (math.isqrt(h.shape[0]),) * 2
                h = h.T.reshape(h.shape[1], *hw)
            out[(l, s)] = h
        return out


@torch.no_grad()
def word_attention(step: int, layers: list[int], words: list[int]) -> torch.Tensor:
    """Text UNets: how much each picture position of the last run (picture 0, the call with the prompt) looks at each word
    (the sum over its tokens), mean over heads and the unit's cross-attentions: (len(layers), len(words), h, w) on the
    largest grid among the units. One model call."""
    with SESSION.lock:
        run = _current(LAST, LAST.use_stack)
        seen: dict = {l: [] for l in layers}

        def watch(l):
            def pre(attn, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                enc = kwargs["encoder_hidden_states"]
                if attn.norm_cross:
                    enc = attn.norm_encoder_hidden_states(enc)
                q, k = attn.to_q(h), attn.to_k(enc)
                if attn.norm_q is not None:
                    q = attn.norm_q(q)
                if attn.norm_k is not None:
                    k = attn.norm_k(k)
                p = attn.get_attention_scores(attn.head_to_batch_dim(q), attn.head_to_batch_dim(k))   # (B*heads, HW, T)
                p = p[:attn.heads].float().mean(0).cpu()                                              # picture 0
                seen[l].append(torch.stack([p[:, run.spans[w]].sum(-1) for w in words]))
            return pre

        x = run.xs[step][:1].to(SESSION.device, SESSION.dtype)
        handles = []
        try:
            with STACK.run(use_stack=run.use_stack, step=step):
                handles = [b.attn2.register_forward_pre_hook(watch(l), with_kwargs=True)
                           for l in layers for b in SESSION.layers[l].attn.transformer_blocks]
                call(run, x, run.timesteps[step])
        finally:
            for h in handles:
                h.remove()
        maps = [torch.stack(seen[l]).mean(0) for l in layers]                       # (words, HW) each
        maps = [m.reshape(1, len(words), math.isqrt(m.shape[1]), -1) for m in maps]
        big = max((m.shape[-2:] for m in maps), key=lambda s: s[0])
        return torch.cat([torch.nn.functional.interpolate(m, size=big, mode="bilinear") for m in maps])


def state() -> dict:
    global VERSION, _LORAS
    seen = LR.effective_key(), parts.key("vae")
    if seen != _LORAS:                          # cached pictures, maps and features of the run are no longer the model's
        _LORAS = seen
        VERSION += 1
    r = LAST
    if r is None:
        return {"has_run": False, "seed": None, "n": 0, "scheduler": None, "n_steps": 0, "timesteps": [], "use_stack": True,
                "stale": False, "version": VERSION}
    text = {} if r.prompt is None else {"prompt": r.prompt, "negative": r.negative, "guidance": r.guidance, "size": r.size,
                                        "words": r.words, "edits": len(r.edits), "plain": r.plain is not None or bool(parts.key("vae")) and parts.plain_latents(r) is not None}
    return {**text, "has_run": True, "seed": r.seed, "n": r.n, "scheduler": r.scheduler, "n_steps": len(r.timesteps),
            "timesteps": r.timesteps, "use_stack": r.use_stack, "stale": r.use_stack and r.stack_key != _stack_key() or r.loras != LR.effective_key(),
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
