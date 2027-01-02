"""Text-to-image and text-to-video transformers (Qwen-Image 2.1, MOSS-Image, LTX 2.5, MiniMax H3) from single model files: the transformer with compressed
weights (core/stream.py), its text encoder and VAE, and a seeded sampling loop that runs under the Stack. What differs
between the models is in core/dit_models.py, core/ltx.py and core/h3.py. See docs/PLAN_1.4.md and docs/PLAN_1.5.md. A video is a picture
with one more axis: grid = (latent frames, h, w). diffusers is imported only when used."""
from __future__ import annotations

import hashlib
import io
import math
import os
import time
from statistics import median
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import torch

from . import db, dit_models, h3, ltx, parts, stream
from . import lora as LR
from .diffusion import png_bytes, to_uint8
from .dit_models import MOSS, QWEN
from .hooks import STACK, Intervention
from .modelfile import EXTS, ModelFile
from .session import SESSION

FAMILIES = (QWEN, MOSS, ltx.LTX25, h3.MINIMAX_H3)
TOKENIZER, SYSTEM, TEMPLATE = QWEN.tokenizer, QWEN.system, QWEN.template
PATCH = 16                                              # pixels per picture token, one side
SIZES = range(256, 513, 32)
RESERVE = .85 * 2 ** 30                                 # GPU memory left free of blocks: activations and unpacked weights
PREFIX = "model.diffusion_model."
NAMES = " or ".join(f.name for f in FAMILIES)


# ---------------------------------------------------------------- the files
def _names(mf: ModelFile) -> dict[str, str]:
    """The model's tensor name -> the file's."""
    return {n.removeprefix(PREFIX): n for n in mf.names()}


def family_of(mf: ModelFile):
    """The family of an image model file, by its tensor names; None: none of them."""
    names = _names(mf)
    return next((f for f in FAMILIES if all(m in names for m in f.marks)), None)


def is_dit(mf: ModelFile) -> bool:
    return family_of(mf) is not None


def is_dit_file(path) -> bool:
    try:
        return is_dit(ModelFile(str(path)))
    except Exception:                                   # a damaged file: the VAE loader says what is wrong with it
        return False


def _candidates(path: str):
    """The files of the model's folder and of its sibling folders, then everything below WB_MODEL_DIRS."""
    own = os.path.dirname(os.path.abspath(path))
    parent = os.path.dirname(own)
    near = [own]
    try:
        near += sorted(e.path for e in os.scandir(parent) if e.is_dir() and e.path != own and not e.name.startswith("."))
    except OSError:
        pass
    seen = set()
    for folder in near:
        try:
            files = sorted(e.path for e in os.scandir(folder) if e.is_file())
        except OSError:
            continue
        for f in files:
            if f.lower().endswith(EXTS) and f not in seen:
                seen.add(f)
                yield f
    for folder in os.environ.get("WB_MODEL_DIRS", "").split(os.pathsep):
        if not folder.strip():
            continue
        for root, dirs, files in os.walk(os.path.abspath(os.path.expanduser(folder.strip()))):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for f in sorted(files):
                p = os.path.join(root, f)
                if f.lower().endswith(EXTS) and p not in seen:
                    seen.add(p)
                    yield p


def find_parts(path) -> dict:
    """{"text_encoder": path | None, "vae": path | None, "missing": [str]} for an image model file; a family that needs a
    LoRA (MiniMax H3) also has "lora"."""
    mf = ModelFile(str(path))
    family = family_of(mf)
    names = _names(mf)
    width, channels = family.widths(mf, names)
    fits = {"text_encoder": lambda other: family.is_encoder(other, width), "vae": lambda other: family.is_vae(other, channels)}
    if hasattr(family, "is_lora"):
        fits["lora"] = lambda other: family.is_lora(other, mf, names)
    found = dict.fromkeys(fits)
    for p in _candidates(str(path)):
        if all(found.values()):
            break
        if not p.lower().endswith(".safetensors") or os.path.abspath(p) == mf.path:
            continue
        try:
            other = ModelFile(p)
            role = next((r for r, test in fits.items() if found[r] is None and test(other)), None)
            if role:
                found[role] = p
        except Exception:
            continue
    what = family.parts(width, channels)
    found["missing"] = [f"no {what[k]} in the folders beside this file or in WB_MODEL_DIRS" for k, v in found.items() if v is None]
    return found


# ---------------------------------------------------------------- the transformer
def build(path, device: str, dtype: torch.dtype, parts: dict | None = None) -> torch.nn.Module:
    """The model on `device`: Linear weights stay compressed in RAM (MiniMax H3's blocks: in the file, see _hold), the few
    other parameters are unpacked. parts: what find_parts gave, for a LoRA."""
    mf = ModelFile(str(path))
    family = family_of(mf)
    names = family.names(mf, _names(mf))

    def shape(n):
        if n not in names:
            raise ValueError(f"the file lacks the tensor {n}")
        return mf.shape(names[n])

    with torch.device("meta"):
        model = family.empty(names, shape)
    want = model.state_dict()
    missing, extra = sorted(set(want) - set(names)), sorted(set(names) - set(want))
    wrong = [k for k in want if k in names and tuple(mf.shape(names[k])) != tuple(want[k].shape)]
    if missing or extra or wrong:
        raise ValueError(f"the tensors do not fit {family.name}: " + "; ".join(
            f"{len(x)} {what}, e.g. {', '.join(x[:3])}" for what, x in
            (("missing", missing), ("unexpected", extra), ("of the wrong shape", wrong)) if x))
    on_demand = family.blocks + "." if getattr(family, "from_file", False) else None
    stream.fill(model, mf, names, device, dtype, on_demand)
    if hasattr(family, "is_lora"):
        lora = ModelFile((parts or find_parts(path))["lora"])
        stream.add_lora(model, names, lora, dtype)
        lora.close()
    family.finish(model)
    return model.eval()


def family():
    """The family of the loaded model."""
    return SESSION._dit["family"]


def _gpu() -> bool:
    return str(SESSION.device).startswith("cuda")


def _place():
    """Put what fits on the GPU: the small layers always, then as many blocks as leave RESERVE free."""
    if not _gpu():
        return
    model = SESSION.model
    for name, part in model.named_children():
        if name != family().blocks:
            stream.place([part], float("inf"))
    blocks = SESSION.layers
    held = sum(m.gpu.numel() for m in stream.linears(blocks) if m.gpu is not None)
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    SESSION._dit["blocks_on_gpu"] = stream.place(blocks, free + held - getattr(family(), "reserve", RESERVE))


def _hold():
    """A family whose blocks stay in the file (MiniMax H3) has three places for one: the GPU (_place did that), RAM while
    family.ram_spare stays free, else read from the file at every step. Chosen once, at load."""
    if not getattr(family(), "from_file", False):
        return
    on_gpu = in_ram = 0
    for block in SESSION.layers:
        parts = stream.linears(block)
        if all(m.gpu is not None for m in parts):
            on_gpu += 1
        elif psutil.virtual_memory().available - sum(m.nbytes for m in parts) >= family().ram_spare:
            for m in parts:
                m.hold()
            in_ram += 1
    SESSION._dit.update(blocks_in_ram=in_ram, blocks_from_file=SESSION.n_layers - on_gpu - in_ram)
    stream.Reader(SESSION.layers)


def _offload():
    """Give the GPU to the text encoder or the VAE; the weights come back from RAM with the next model call."""
    if _gpu():
        stream.place(SESSION.model.children(), 0)
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- text
_TEXT: dict[str, tuple] = {}
_ADDED: dict[str, torch.Tensor] = {}


def _text_key(path: str, prompt: str) -> str:
    st = os.stat(path)
    what = (os.path.abspath(path), st.st_size, st.st_mtime_ns, family().template, prompt, str(SESSION.dtype))
    if getattr(family(), "text_uses_model", False):
        for source in (SESSION.source, SESSION._dit["parts"].get("lora")):
            if source:
                m = os.stat(source)
                what += (os.path.abspath(source), m.st_size, m.st_mtime_ns)
    what = repr(what)
    return hashlib.sha1(what.encode()).hexdigest()


def _keys(path: str, prompts: list[str], use_stack: bool, extra) -> list[str]:
    """One key per prompt; with text edits they are part of it. prompts[0] is the prompt, any others are negative ones."""
    out = []
    for i, p in enumerate(prompts):
        edits = parts.key("text", use_stack, extra, i > 0)
        out.append(_text_key(path, p) + ("+" + edits if edits else ""))
    return out


def added(prompt: str, use_stack: bool = True, extra=None) -> torch.Tensor | None:
    """(layers, tokens) RMS of what each encoder layer added; None when the prompt was not encoded in this session."""
    return _ADDED.get(_keys(SESSION._dit["parts"]["text_encoder"], [prompt or " "], use_stack, extra)[0])


@torch.no_grad()
def encode(prompts: list[str], use_stack: bool = True, extra=None) -> list[tuple[torch.Tensor, list[str]]]:
    """[(embeddings (T, width) on the CPU, the T tokens as text)] under the Stack's text edits. The encoder is read one
    layer at a time and freed. Edited results are never written to disk."""
    with SESSION.lock:
        _require()
        path = SESSION._dit["parts"]["text_encoder"]
        prompts = [p or " " for p in prompts]                # no BOS token: an empty prompt would give nothing to read
        keys = _keys(path, prompts, use_stack, extra)
        folder = db.DATA / "text_cache"
        todo = {}
        for i, (k, p) in enumerate(zip(keys, prompts)):
            if k not in _TEXT and "+" not in k and (folder / f"{k}.pt").exists():
                d = torch.load(folder / f"{k}.pt", weights_only=True)
                if "added" in d:
                    _ADDED[k] = d["added"]
                    _ADDED[k].resid = d["resid"].float()
                if "added" in d or not getattr(family(), "has_parts", False):    # an older file lacks what each layer did: encode once more
                    _TEXT[k] = d["emb"], d["tokens"]
            if k not in _TEXT:
                todo[k] = p, parts.active("text", use_stack, extra, i > 0)
        if todo:
            _offload()
            folder.mkdir(parents=True, exist_ok=True)
            rows, states = [[] for _ in todo], [[] for _ in todo]
            ivs = [v for _, v in todo.values()]
            more = {"watch": lambda layer, n, i, drop: parts.text_layer(layer, n, ivs[i], offset=drop, added=rows[i],
                                                                       states=states[i])} \
                if getattr(family(), "has_parts", False) else {}
            outs = family().run_encoder(path, [p for p, _ in todo.values()], SESSION.model, SESSION.device, SESSION.dtype, **more)
            dit_models.free()
            for k, out, r in zip(todo, outs, rows):
                _TEXT[k] = out
                if r:
                    _ADDED[k] = torch.stack(r)
                    _ADDED[k].resid = torch.stack(states[list(todo).index(k)])
                if "+" not in k:
                    seen = {"added": _ADDED[k].clone(), "resid": _ADDED[k].resid.half()} if r else {}
                    torch.save({"emb": out[0], "tokens": out[1], **seen}, folder / f"{k}.pt")
        return [_TEXT[k] for k in keys]


# ---------------------------------------------------------------- VAE
_VAE: tuple | None = None               # (path, model on the CPU)


def load_vae():
    """The VAE of the loaded model, on the CPU; read once."""
    global _VAE
    with SESSION.lock:
        _require()
        path = SESSION._dit["parts"]["vae"]
        if _VAE is None or _VAE[0] != path:
            if family().video:
                _VAE = path, family().load_vae(path, SESSION.dtype)
            else:
                from . import image_vae
                _VAE = path, image_vae.load_file(Path(path), "bfloat16" if SESSION.dtype == torch.bfloat16 else "float32")
        return _VAE[1]


@torch.no_grad()
def decode(latent: torch.Tensor, use_stack: bool = True, extra=None, maps: list | None = None) -> torch.Tensor:
    """(channels, h, w) of picture tokens -> picture (3, 16h, 16w) in [-1, 1] on the CPU.
    Video: (channels, F, h, w) -> (frames, 3, 32h, 32w); the family says how frames and latent frames go together."""
    with SESSION.lock:
        vae = load_vae()
        z = None if family().video else family().vae_input(vae, latent, SESSION.dtype)
        _offload()
        try:
            vae.to(SESSION.device)
            if family().video:
                y = family().run_vae(vae, latent, SESSION.device, SESSION.dtype)
            else:
                with parts.vae_hooks(vae, use_stack, extra, maps):
                    y = family().vae_output(vae.decode(z.to(SESSION.device)).sample).float().cpu()
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            raise RuntimeError("out of memory in the VAE: lower the size or free GPU memory") from e
        finally:
            vae.to("cpu")
            if _gpu():
                torch.cuda.empty_cache()
        return y


# ---------------------------------------------------------------- sampling
@dataclass
class Run:                      # tensors on the CPU
    prompt: str
    negative: str
    size: int
    steps: int
    guidance: float
    seed: int
    use_stack: bool
    timesteps: list[float]
    xs: torch.Tensor            # (steps+1, channels, h, w) float32: xs[0] = the noise; video: (steps+1, channels, F, h, w)
    x0s: torch.Tensor           # (steps, channels, h, w): the clean latent predicted at every step
    tokens: list[str]           # the prompt tokens the transformer sees
    grid: tuple                 # (h, w); video: (latent frames, h, w)
    emb: torch.Tensor           # (T, width)
    neg: torch.Tensor | None    # the negative prompt's, when guidance > 1
    edits: list                 # the Stack items it was made with
    seconds: float = 0.0
    step_seconds: float = 0.0   # per denoising step, without reading the text encoder
    plain: torch.Tensor | None = None       # the finished latent without the Stack, when asked for
    frames: int | None = None               # video: pictures in the finished video, and how fast they play
    fps: float | None = None
    aux: torch.Tensor | None = None         # video: (steps+1, tokens, channels), the audio stream that runs along
    text_key: str = ""                      # parts.key("text") the embeddings were made with
    text_added: tuple | None = None         # (tokens, (layers, tokens) RMS of what each encoder layer added, or None)


LAST: Run | None = None
VERSION = 0                     # bumped whenever LAST changes (clients key their image caches on it)
_SEEN = ""                      # the VAE edits when state() was last asked
_PNG: dict = {}
_VIEWS: dict = {}               # (version, step, the Stack) -> views()
_RESID: dict = {}               # (version, step, the Stack) -> resid()'s stream of every token, float16
RESID_BYTES = 200e6             # the most _RESID holds
_VIDEO: dict = {}               # (version, step, which) -> (frames, H, W, 3) uint8: decoding a video takes seconds


def reset():
    """A model was loaded or unloaded."""
    global LAST, VERSION, _VAE
    LAST, _VAE = None, None
    _PNG.clear()
    _VIDEO.clear()
    _VIEWS.clear()
    _RESID.clear()
    _TEXT.clear()
    _ADDED.clear()
    parts.reset()
    VERSION += 1


def _require():
    SESSION.require()
    if SESSION.kind != "dit":
        raise ValueError(f"this needs a text-to-image or text-to-video transformer ({NAMES})")


def _call(x: torch.Tensor, t: torch.Tensor, emb: torch.Tensor, grid: tuple, uncond: bool = False) -> torch.Tensor:
    """One call of the transformer. x: (1, picture tokens, channels); video: the audio tokens follow."""
    return family().call(SESSION.model, x, t, emb, grid, uncond, SESSION.device, SESSION.dtype)


def _loop(noise, emb, neg, grid, steps, guidance, use_stack, extra, todo, tap=None, live=None):
    n = math.prod(grid)                                     # picture tokens; what follows them is the audio stream
    sched = family().scheduler(steps, n)
    x = noise.to(SESSION.device)
    xs, x0s = [noise.float()], []
    act = SESSION.ACT
    try:
        for s in todo(range(len(sched.timesteps))):
            act.update(step=s, n_steps=steps)
            t = sched.timesteps[s]
            read = tap is not None and s in tap[1]
            with STACK.run(use_stack=use_stack, extra=list(extra or []) + (live(s, x) if live else []), step=s,
                           capture=tap[0] if read else None) as cap:
                v = _call(x, t, emb, grid)
            if read:
                tap[2](s, cap)
            if neg is not None:
                with STACK.run(use_stack=use_stack, extra=extra, step=s, cond_len=len(emb)):
                    u = _call(x, t, neg, grid, uncond=True)
                v = u + guidance * (v - u)
            x0s.append((x.float() - float(sched.sigmas[s]) * v.float()).cpu())
            x = sched.step(v, t, x, return_dict=False)[0]
            xs.append(x.float().cpu())
    finally:
        act.pop("step", None)
        act.pop("n_steps", None)

    def maps(items):                                    # (1, tokens, channels) each -> (len, channels, *grid)
        y = torch.cat(items)[:, :n]
        return y.transpose(1, 2).reshape(len(items), -1, *grid)

    aux = torch.cat(xs)[:, n:].clone() if family().video else None
    return maps(xs), maps(x0s), [float(t) for t in sched.timesteps], aux


@torch.no_grad()
def sample(prompt: str, negative: str = "", size: int = 256, steps: int | None = None, guidance: float | None = None, seed: int = 0,
           use_stack: bool = True, extra: list[Intervention] | None = None, progress=None, keep: bool = False,
           plain: bool = False, frames: int | None = None, tap: tuple | None = None, live=None) -> Run:
    """A seeded run. With an empty Stack it equals the model's official pipeline at the same seed and settings (Qwen-Image:
    diffusers' QwenImage21Pipeline). steps, guidance: None = the model's own defaults.
    progress(iterable, total=, desc=) as in core/diffusion.py. plain: also run without the Stack, into Run.plain.
    frames: video models only, one of the family's frame_counts.
    tap = (pairs, steps, fn): at those steps fn(step, captured) is given what the call with the prompt held at pairs.
    live = fn(step, x): further edits of the call with the prompt, made from the latent that step starts from."""
    global LAST, VERSION
    with SESSION.lock:
        _require()
        if size not in SIZES:
            raise ValueError(f"size must be {SIZES.start}..{SIZES[-1]} and a multiple of {SIZES.step}, got {size}")
        video = family().video
        if video:
            frames = family().frames if frames is None else frames
            counts = family().frame_counts
            if frames not in counts:
                raise ValueError(f"frames must be {family().frame_rule}, from {counts[0]} to {counts[-1]}, got {frames}")
            if guidance is not None and guidance > 1:
                raise ValueError(f"{family().name} is distilled: it runs without guidance (guidance 1)")
            negative = ""
        elif frames is not None:
            raise ValueError("frames is for video models: the loaded model makes pictures")
        steps = family().steps if steps is None else steps
        guidance = family().guidance if guidance is None else guidance
        if not 1 <= steps <= 100:
            raise ValueError(f"steps must be 1..100, got {steps}")
        start = time.time()
        cfg = guidance > 1
        texts = encode([prompt] + ([negative] if cfg else []), use_stack, extra)
        text_key = parts.key("text", use_stack, extra)
        text_added = None if video else (texts[0][1], added(prompt, use_stack, extra))
        emb, tokens = texts[0]
        neg = texts[1][0] if cfg else None
        grid = family().grid(size, frames) if video else (size // PATCH, size // PATCH)
        _place()
        noise = family().noise(SESSION.model, grid, int(seed), SESSION.dtype)
        edits = [i.describe() for i in STACK.stack if i.enabled] if use_stack else []
        edits += [i.describe() for i in extra or []]

        ticks: list[float] = []

        def todo(desc):
            def go(r):
                for s in r if progress is None else progress(r, total=len(r), desc=desc):
                    ticks.append(time.time())
                    yield s
            return go

        xs, x0s, timesteps, aux = _loop(noise, emb, neg, grid, steps, guidance, use_stack, extra, todo("denoising"), tap, live)
        run = Run(prompt, negative, size, steps, float(guidance), int(seed), bool(use_stack), timesteps, xs, x0s, tokens,
                  grid, emb, neg, edits, frames=frames, fps=family().fps if video else None, aux=aux,
                  text_key=text_key, text_added=text_added)
        ticks.append(time.time())
        # the median: the first steps after loading wait for the disk and would spoil the estimate
        run.step_seconds = round(median(b - a for a, b in zip(ticks, ticks[1:])), 2)
        if plain and edits:
            if parts.only_vae(edits):                        # the same latents: only the decode differs
                run.plain = xs[-1]
            else:
                if text_key:
                    clean = encode([prompt] + ([negative] if cfg else []), use_stack=False)
                    emb, neg = clean[0][0], clean[1][0] if cfg else None
                    _place()
                run.plain = _loop(noise, emb, neg, grid, steps, guidance, False, None, todo("without the Stack"))[0][-1]
        run.seconds = round(time.time() - start, 1)
        if keep:
            LAST = run
            VERSION += 1
            _PNG.clear()
            _VIDEO.clear()
            if SESSION._dit["grid"] != grid:
                from . import structure
                SESSION._dit["grid"] = grid
                structure._CACHE.clear()                # it holds the grid
        return run


def current() -> Run:
    _require()
    if LAST is None:
        raise ValueError(f"no {'video yet: run Text to video' if family().video else 'picture yet: run Text to image'} first")
    return LAST


def _replay(step: int, which: str, use_stack: bool | None, capture=None, watch=None):
    """One model call as the last run made it at `step`, under the Stack."""
    run = current()
    if not 0 <= step < run.steps:
        raise ValueError(f"step {step} out of range 0..{run.steps - 1}")
    if which not in ("cond", "uncond"):
        raise ValueError("which must be cond or uncond")
    if which == "uncond" and run.neg is None:
        raise ValueError("this run had no uncond call (guidance 1 or less)")
    emb, neg = run.emb, run.neg
    use = run.use_stack if use_stack is None else use_stack
    if parts.key("text", use) != run.text_key:               # the text edits are no longer the run's
        texts = encode([run.prompt] + ([run.negative] if neg is not None else []), use)
        emb, neg = texts[0][0], None if neg is None else texts[1][0]
    _place()
    x = run.xs[step].flatten(1).T[None]
    if run.aux is not None:
        x = torch.cat([x, run.aux[step][None]], 1)
    x = x.to(SESSION.device, family().latent_dtype(SESSION.dtype))
    t = torch.tensor(run.timesteps[step], dtype=torch.float32)
    handles = []
    try:
        with STACK.run(use_stack=use, step=step, capture=capture,
                       cond_len=len(emb) if which == "uncond" else None) as cap:
            handles = watch() if watch else []
            _call(x, t, emb if which == "cond" else neg, run.grid, which == "uncond")
    finally:
        for h in handles:
            h.remove()
    return cap


@torch.no_grad()
def features(step: int, pairs: list[tuple[int, str]], which: str = "cond", use_stack: bool | None = None) -> dict:
    """Captured after the edits: {(block, site): (tokens, width)}; the prompt tokens come first, then the picture's
    (video: latent frame by latent frame; LTX 2.5's stream holds no prompt tokens)."""
    with SESSION.lock:
        _require()
        pairs = [(int(l), s) for l, s in pairs]
        for l, s in pairs:
            SESSION.module_for(l, s)                    # a clear error before anything runs
        cap = _replay(step, which, use_stack, capture=pairs)
        for l, s in pairs:
            if not cap[(l, s)]:
                raise ValueError(f"block {l} is left out of the uncond call")
        return {p: cap[p][0][0] for p in pairs}


def views(step: int) -> dict:
    """What the 3-D view shows of a step, from one model call and remembered: {"maps": maps(), "words": attention() over all
    blocks}. A video asks for it once per latent frame."""
    with SESSION.lock:
        current()
        key = (VERSION, step, repr(STACK.describe()), LR.state_key())
        if key not in _VIEWS:
            words: dict = {}
            added = maps(step, words)
            while len(_VIEWS) > 63:
                _VIEWS.pop(next(iter(_VIEWS)))
            _VIEWS[key] = {"maps": added, "words": words}
        return _VIEWS[key]


@torch.no_grad()
def maps(step: int, words: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """RMS of what each block adds to the stream: (blocks, *grid) for the picture tokens, (blocks, prompt tokens);
    with cross-attention (LTX 2.5) the stream holds no prompt tokens. words: filled with what attention() returns for all blocks."""
    with SESSION.lock:
        run = current()
        n, T = SESSION.n_layers, 0 if family().cross else len(run.emb)
        total: list = []

        def add(p):
            total[:] = [total[0] + p if total else p]

        def watch():
            return [h for b in SESSION.layers for h in family().watch_attention(b, run.grid, list(range(len(run.tokens))), add)]

        before, out = [None] * n, [None] * n

        def pre(h, l):
            before[l] = h.detach()

        def post(h, l):
            out[l] = (h.float() - before[l].float()).pow(2).mean(-1).sqrt()[0].cpu()
            before[l] = None

        taps = [(l, site, lambda h, l=l, fn=fn: fn(h, l)) for l in range(n) for site, fn in (("resid_pre", pre), ("resid_post", post))]
        _replay(step, "cond", None, capture=taps, watch=watch if words is not None else None)
        if words is not None:
            words.update(tokens=run.tokens, h=run.grid[-2], w=run.grid[-1],
                         maps=(total[0] / n).T.reshape(len(run.tokens), *run.grid))
        rms = torch.stack(out)
        return rms[:, T:].reshape(n, *run.grid), rms[:, :T]


@torch.no_grad()
def resid(step: int, row: int | None = None, col: int | None = None, word: int | None = None) -> dict:
    """The stream after every block (resid_post) at one token: prompt word `word`, else picture square (row, col), default the
    centre. -> {row, col, word, token, vectors: one float16 (width,) per block, None where a block is skipped}. One model call;
    the whole stream is kept for the next token when it is small."""
    with SESSION.lock:
        run = current()
        if family().video:
            raise ValueError("pictures only: this is not made for video models yet")
        h, w = run.grid
        T = 0 if family().cross else len(run.emb)
        if word is not None:
            if not 0 <= word < min(T, len(run.tokens)):
                raise ValueError(f"word must be 0..{min(T, len(run.tokens)) - 1}" if T else "this model keeps no prompt words in its stream")
            pos, row, col = word, None, None
        else:
            row, col = h // 2 if row is None else row, w // 2 if col is None else col
            if not (0 <= row < h and 0 <= col < w):
                raise ValueError(f"row must be 0..{h - 1} and col 0..{w - 1}")
            pos = T + row * w + col
        n = SESSION.n_layers
        key = (VERSION, step, repr(STACK.describe()), LR.state_key())
        got = _RESID.get(key)
        if got is None:
            got, whole = {}, []

            def take(x, l):
                x = x[0]
                whole.append(n * x.numel() * 2 <= RESID_BYTES)
                got[l] = (x if whole[-1] else x[pos:pos + 1]).half().cpu()

            _replay(step, "cond", None, capture=[(l, "resid_post", lambda x, l=l: take(x, l)) for l in range(n)])
            if all(whole):
                size = lambda d: sum(v.numel() * 2 for v in d.values())
                while _RESID and size(got) + sum(map(size, _RESID.values())) > RESID_BYTES:
                    _RESID.pop(next(iter(_RESID)))
                _RESID[key] = got
            else:
                pos = 0                                     # only the asked token was kept
        return {"row": row, "col": col, "word": word, "token": None if word is None else run.tokens[word],
                "vectors": [got[l][pos] if l in got else None for l in range(n)]}


@torch.no_grad()
def attention(step: int, layers: list[int], tokens: list[int] | None = None, per_block: bool = False) -> dict:
    """How much each picture token looks at each prompt token, mean over heads and blocks: maps (len(tokens), *grid);
    per_block: one set per block of `layers`, (len(layers), len(tokens), *grid). One model call either way."""
    with SESSION.lock:
        run = current()
        T = len(run.tokens)
        tokens = list(range(T)) if tokens is None else [int(t) for t in tokens]
        if any(not 0 <= t < T for t in tokens):
            raise ValueError(f"prompt tokens are 0..{T - 1}")
        if not layers or any(not 0 <= l < SESSION.n_layers for l in layers):
            raise ValueError(f"blocks are 0..{SESSION.n_layers - 1}")
        seen: dict = {}                                     # block -> (picture tokens, len(tokens))
        blocks = SESSION.layers

        def watch():
            return [h for l in layers for h in
                    family().watch_attention(blocks[l], run.grid, tokens, lambda p, l=l: seen.__setitem__(l, p))]

        _replay(step, "cond", None, watch=watch)
        maps = torch.stack([seen[l].T for l in layers]).reshape(len(layers), len(tokens), *run.grid)
        return {"tokens": run.tokens, "h": run.grid[-2], "w": run.grid[-1], "maps": maps if per_block else maps.mean(0)}


@torch.no_grad()
def frame_attention(step: int, layers: list[int]) -> torch.Tensor:
    """Video: how much each latent frame looks at each latent frame (self-attention, mean over heads and the frame's tokens):
    (len(layers), F, F), rows sum to 1. One model call."""
    with SESSION.lock:
        run = current()
        if not family().video:
            raise ValueError("pictures have no frames: this is for video models")
        if not layers or any(not 0 <= l < SESSION.n_layers for l in layers):
            raise ValueError(f"blocks are 0..{SESSION.n_layers - 1}")
        seen: dict = {}
        blocks = SESSION.layers

        def watch():
            return [h for l in layers for h in
                    family().watch_frames(blocks[l], run.grid, lambda p, l=l: seen.__setitem__(l, p))]

        _replay(step, "cond", None, watch=watch)
        return torch.stack([seen[l] for l in layers])


# ---------------------------------------------------------------- video results
def _uint8(video: torch.Tensor) -> np.ndarray:
    return ((video.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()


def video(step: int = -1, which: str = "x") -> np.ndarray | None:
    """(frames, H, W, 3) uint8, decoded and cached: x = the finished video (a noisy step has only a preview), x0 = the
    one predicted at `step`, plain = without the Stack (None if not made)."""
    with SESSION.lock:
        run = current()
        if which == "plain":
            latent, step = run.plain, -1
        elif which == "x":
            latent, step = run.xs[-1], -1
        else:
            latent, step = run.x0s[step], step % run.steps
        if latent is None:
            return None
        key = (VERSION, step, which)
        if key not in _VIDEO:
            if len(_VIDEO) >= 32:
                _VIDEO.clear()
            _VIDEO[key] = _uint8(decode(latent))
        return _VIDEO[key]


def _preview(run: Run, step: int) -> np.ndarray:
    """A noisy latent as a rough video: a linear map latent -> colour, fitted by least squares on the finished video (each
    latent cell against the mean colour of its pixels)."""
    final = torch.from_numpy(video()).float() / 255                       # (frames, H, W, 3)
    F_, h, w = run.grid
    of = [family().latent_of(t) for t in range(run.frames)]               # the latent frame of every frame
    cells = torch.stack([final[[t for t, f in enumerate(of) if f == k]].mean(0) for k in range(F_)])
    cells = cells.reshape(F_, h, cells.shape[1] // h, w, -1, 3).mean((2, 4)).reshape(-1, 3)

    def design(latent):
        x = latent.flatten(1).T.double()
        return torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], 1)

    A = design(run.xs[-1])
    # a little ridge: there can be fewer cells than channels
    W = torch.linalg.solve(A.T @ A + .1 * torch.eye(A.shape[1], dtype=torch.float64), A.T @ cells.double())
    small = (design(run.xs[step]) @ W).float().clamp(0, 1).reshape(F_, h, w, 3)
    big = torch.nn.functional.interpolate(small.permute(0, 3, 1, 2), size=final.shape[1:3], mode="bilinear")
    return (big.permute(0, 2, 3, 1)[of] * 255).round().byte().numpy()


def clip(which: str = "x") -> bytes | None:
    """The finished video as an animated WebP (which: x, or plain = without the Stack; None if not made)."""
    from PIL import Image
    if which not in ("x", "plain"):
        raise ValueError("which must be x or plain")
    with SESSION.lock:
        frames = video(-1, which)
        if frames is None:
            return None
        fps = current().fps
    pictures = [Image.fromarray(f) for f in frames]
    ends = [round((i + 1) * 1000 / fps) for i in range(len(pictures))]
    out = io.BytesIO()
    pictures[0].save(out, "WEBP", save_all=True, append_images=pictures[1:], loop=0, quality=90,
                     duration=[b - a for a, b in zip([0] + ends, ends)])
    return out.getvalue()


# ---------------------------------------------------------------- results
def _video_frame(step: int, which: str, t: int) -> bytes | None:
    from PIL import Image
    run = current()
    if which not in ("x", "x0", "plain"):
        raise ValueError("which must be x, x0 or plain")
    n = len(run.xs) if which == "x" else len(run.x0s)
    if which != "plain" and not -1 <= step < n:
        raise ValueError(f"step must be -1..{n - 1}")
    if not 0 <= t < run.frames:
        raise ValueError(f"t must be 0..{run.frames - 1}")
    noisy = which == "x" and 0 <= step < run.steps
    key = (VERSION, step, which, t)
    if key not in _PNG:
        if noisy:
            if (VERSION, step, "preview") not in _VIDEO:
                _VIDEO[(VERSION, step, "preview")] = _preview(run, step)
            frames = _VIDEO[(VERSION, step, "preview")]
        else:
            frames = video(step, which)
        if frames is None:
            return None
        if len(_PNG) > 256:
            _PNG.clear()
        out = io.BytesIO()
        Image.fromarray(frames[t]).save(out, "PNG")
        _PNG[key] = out.getvalue()
    return _PNG[key]


def frame(step: int = -1, which: str = "x", t: int = 0) -> bytes | None:
    """PNG of the noisy latent (x), the predicted picture (x0) or the run without the Stack (plain; None if not made).
    step -1 = the finished picture. Video: frame `t` of it, a noisy latent as a quick preview."""
    with SESSION.lock:
        run = current()
        if family().video:
            return _video_frame(step, which, t)
        use = run.use_stack and which != "plain"
        if which == "plain":
            latent, step = parts.plain_latents(run) if parts.key("vae") else run.plain, -1
        elif which in ("x", "x0"):
            frames = run.xs if which == "x" else run.x0s
            if not -1 <= step < len(frames):
                raise ValueError(f"step must be -1..{len(frames) - 1}")
            latent = frames[step]
        else:
            raise ValueError("which must be x, x0 or plain")
        if latent is None:
            return None
        key = (VERSION, step, which, parts.key("vae", use))
        if key not in _PNG:
            if len(_PNG) > 256:
                _PNG.clear()
            _PNG[key] = png_bytes(to_uint8(decode(latent, use_stack=use)))
        return _PNG[key]


def _video_rules(f, frames: int) -> dict:
    """What a front end needs to know about a video family: the frame counts, and the latent frame of every frame."""
    return {"frame_counts": list(f.frame_counts), "latent_of": [f.latent_of(t) for t in range(frames)], "cross": f.cross}


def state() -> dict:
    global VERSION, _SEEN
    if parts.key("vae") != _SEEN:                   # the pictures are decoded differently now
        _SEEN = parts.key("vae")
        VERSION += 1
    r = LAST
    if r is None:
        f = SESSION._dit["family"] if SESSION._dit else None
        video = {"video": True, "frames": f.frames, "fps": f.fps, **_video_rules(f, f.frames)} \
            if f is not None and f.video else {}
        return {"run": None, "version": VERSION, **video}
    keep = ("prompt", "negative", "size", "steps", "guidance", "seed", "tokens", "timesteps", "edits", "seconds", "step_seconds")
    run = {**{k: getattr(r, k) for k in keep}, "grid": list(r.grid)}
    if r.frames is None:
        return {"run": run, "version": VERSION}
    run.update(video=True, frames=r.frames, fps=r.fps, latent_frames=r.grid[0], **_video_rules(family(), r.frames))
    return {"run": run, "version": VERSION, "video": True}
