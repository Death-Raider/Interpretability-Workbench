"""Qwen-Image 2.1 from single model files: the transformer with compressed weights (core/stream.py), its text encoder and
VAE, and a seeded sampling loop that runs under the Stack. See docs/PLAN_1.4.md. diffusers is imported only when used."""
from __future__ import annotations

import gc
import hashlib
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import db, stream
from .diffusion import png_bytes, to_uint8
from .hooks import STACK, Intervention
from .modelfile import EXTS, ModelFile
from .session import SESSION

TOKENIZER = "Qwen/Qwen3-VL-2B-Instruct"                 # the 8B encoder uses the same one
SYSTEM = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"       # cut off after encoding
TEMPLATE = SYSTEM + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
PATCH = 16                                              # pixels per picture token, one side
SIZES = range(256, 513, 32)
RESERVE = .85 * 2 ** 30                                 # GPU memory left free of blocks: activations and unpacked weights
PREFIX = "model.diffusion_model."
MARKS = ("transformer_blocks.0.attn.to_q.weight", "txt_in.in_layer.weight", "img_in.weight")


# ---------------------------------------------------------------- the files
def _names(mf: ModelFile) -> dict[str, str]:
    """The model's tensor name -> the file's."""
    return {n.removeprefix(PREFIX): n for n in mf.names()}


def is_dit(mf: ModelFile) -> bool:
    names = _names(mf)
    return all(m in names for m in MARKS)


def is_dit_file(path) -> bool:
    try:
        return is_dit(ModelFile(str(path)))
    except Exception:                                   # a damaged file: the VAE loader says what is wrong with it
        return False


def _encoder_prefix(mf: ModelFile, width: int) -> str | None:
    """The name prefix of a Qwen3 text encoder of that width, from names and shapes."""
    tail = "layers.0.self_attn.q_proj.weight"
    names = {n for n in mf.names() if "visual" not in n}
    pre = next((n[:-len(tail)] for n in sorted(names) if n.endswith(tail)), None)
    if pre is None or not {pre + "embed_tokens.weight", pre + "layers.0.self_attn.q_norm.weight",
                           pre + "layers.0.input_layernorm.weight"} <= names:
        return None
    if mf.shape(pre + "layers.0.input_layernorm.weight")[0] != width:
        return None
    if width == 4096 and _n_layers(names, pre) != 36:                   # other 4096-wide models have other depths
        return None
    return pre


def _n_layers(names, pre: str) -> int:
    n = 0
    while f"{pre}layers.{n}.input_layernorm.weight" in names:
        n += 1
    return n


def _is_vae(mf: ModelFile, channels: int) -> bool:
    names = set(mf.names())
    for conv, mark in (("decoder.conv1.weight", "decoder.middle.0.residual.0.gamma"),
                       ("decoder.conv_in.weight", "decoder.mid_block.resnets.0.norm1.gamma")):
        if conv in names and mark in names:
            s = mf.shape(conv)
            return s[1] == channels and (len(s) == 4 or s[2] == 1)       # a video VAE has wider time kernels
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
    """{"text_encoder": path | None, "vae": path | None, "missing": [str]} for an image model file."""
    mf = ModelFile(str(path))
    names = _names(mf)
    width, channels = mf.shape(names["txt_in.text_norm.weight"])[0], mf.shape(names["img_in.weight"])[1]
    found = {"text_encoder": None, "vae": None}
    for p in _candidates(str(path)):
        if all(found.values()):
            break
        if not p.lower().endswith(".safetensors") or os.path.abspath(p) == mf.path:
            continue
        try:
            other = ModelFile(p)
            if found["text_encoder"] is None and _encoder_prefix(other, width) is not None:
                found["text_encoder"] = p
            elif found["vae"] is None and _is_vae(other, channels):
                found["vae"] = p
        except Exception:
            continue
    what = {"text_encoder": f"text encoder (Qwen3-VL 8B .safetensors, width {width}" + (", 36 layers)" if width == 4096 else ")"),
            "vae": f"VAE (Qwen-Image 2.1 .safetensors, {channels} latent channels)"}
    found["missing"] = [f"no {what[k]} in the folders beside this file or in WB_MODEL_DIRS" for k, v in found.items() if v is None]
    return found


# ---------------------------------------------------------------- the transformer
def build(path, device: str, dtype: torch.dtype) -> torch.nn.Module:
    """The model on `device`: Linear weights stay compressed in RAM, the few other parameters are unpacked."""
    from diffusers import QwenImage21Transformer2DModel
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Rope, QwenImage21TemporalTimesteps
    mf = ModelFile(str(path))
    names = _names(mf)

    def shape(n):
        if n not in names:
            raise ValueError(f"the file lacks the tensor {n}")
        return mf.shape(names[n])

    inner, channels = shape("img_in.weight")
    head_dim = shape("transformer_blocks.0.attn.norm_q.weight")[0]
    n_layers = 0
    while f"transformer_blocks.{n_layers}.attn.to_q.weight" in names:
        n_layers += 1
    side = 7 * head_dim // 32 * 2                                       # 128 -> (16, 56, 56)
    with torch.device("meta"):
        model = QwenImage21Transformer2DModel(
            in_channels=channels, out_channels=shape("proj_out.weight")[0], num_layers=n_layers,
            attention_head_dim=head_dim, num_attention_heads=inner // head_dim,
            context_in_dim=shape("txt_in.text_norm.weight")[0], mlp_ratio=shape("transformer_blocks.0.img_mlp.proj.weight")[0] // inner,
            axes_dims_rope=(head_dim - 2 * side, side, side))
    want = model.state_dict()
    missing, extra = sorted(set(want) - set(names)), sorted(set(names) - set(want))
    wrong = [k for k in want if k in names and tuple(mf.shape(names[k])) != tuple(want[k].shape)]
    if missing or extra or wrong:
        raise ValueError("the tensors do not fit Qwen-Image 2.1: " + "; ".join(
            f"{len(x)} {what}, e.g. {', '.join(x[:3])}" for what, x in
            (("missing", missing), ("unexpected", extra), ("of the wrong shape", wrong)) if x))
    pin = str(device).startswith("cuda")
    linear = {n + ".weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    for name in want:
        parent, _, leaf = name.rpartition(".")
        if name in linear:
            raw, fmt = stream.read_raw(mf, names[name], pin=pin)
            above, _, child = parent.rpartition(".")
            setattr(model.get_submodule(above), child, stream.StreamLinear(raw, fmt, tuple(want[name].shape), device, dtype))
        else:
            raw, fmt = stream.read_raw(mf, names[name])
            value = stream.unpack(raw, fmt, tuple(want[name].shape), dtype)
            model.get_submodule(parent)._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)
    # made on the meta device, so they hold nothing: build them again
    model.pos_embed = QwenImage21Rope(theta=10000, axes_dim=list(model.config.axes_dims_rope))
    model.time_text_embed.time_proj = QwenImage21TemporalTimesteps(timestep_dim=256)
    return model.eval()


def _gpu() -> bool:
    return str(SESSION.device).startswith("cuda")


def _place():
    """Put what fits on the GPU: the small layers always, then as many blocks as leave RESERVE free."""
    if not _gpu():
        return
    model = SESSION.model
    for name, part in model.named_children():
        if name != "transformer_blocks":
            stream.place([part], float("inf"))
    blocks = model.transformer_blocks
    held = sum(m.gpu.numel() for m in stream.linears(blocks) if m.gpu is not None)
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    SESSION._dit["blocks_on_gpu"] = stream.place(blocks, free + held - RESERVE)


def _offload():
    """Give the GPU to the text encoder or the VAE; the blocks come back from RAM with the next model call."""
    if _gpu():
        stream.place(SESSION.model.transformer_blocks, 0)
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- text
_TEXT: dict[str, tuple] = {}


def _text_key(path: str, prompt: str) -> str:
    st = os.stat(path)
    what = repr((os.path.abspath(path), st.st_size, st.st_mtime_ns, TEMPLATE, prompt, str(SESSION.dtype)))
    return hashlib.sha1(what.encode()).hexdigest()


@torch.no_grad()
def encode(prompts: list[str]) -> list[tuple[torch.Tensor, list[str]]]:
    """[(embeddings (T, width) on the CPU, the T tokens as text)]. The encoder is read one layer at a time and freed."""
    with SESSION.lock:
        _require()
        path = SESSION._dit["parts"]["text_encoder"]
        prompts = [p or " " for p in prompts]                # no BOS token: an empty prompt would give nothing to read
        keys = [_text_key(path, p) for p in prompts]
        folder = db.DATA / "text_cache"
        todo = {}
        for k, p in zip(keys, prompts):
            if k not in _TEXT and (folder / f"{k}.pt").exists():
                d = torch.load(folder / f"{k}.pt", weights_only=True)
                _TEXT[k] = d["emb"], d["tokens"]
            if k not in _TEXT:
                todo[k] = p
        if todo:
            _offload()
            folder.mkdir(parents=True, exist_ok=True)
            for k, out in zip(todo, _run_encoder(path, list(todo.values()))):
                _TEXT[k] = out
                torch.save({"emb": out[0], "tokens": out[1]}, folder / f"{k}.pt")
        return [_TEXT[k] for k in keys]


def _run_encoder(path: str, prompts: list[str]) -> list[tuple[torch.Tensor, list[str]]]:
    from transformers import AutoTokenizer, Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    drop = len(tok(SYSTEM)["input_ids"])
    mf = ModelFile(path)
    pre = _encoder_prefix(mf, SESSION.model.config.context_in_dim)
    if pre is None:
        raise ValueError(f"{Path(path).name} is not the text encoder of this model")

    def shape(n):
        return mf.shape(pre + n)

    head_dim = shape("layers.0.self_attn.q_norm.weight")[0]
    config = Qwen3Config(
        hidden_size=shape("layers.0.input_layernorm.weight")[0], num_hidden_layers=_n_layers(set(mf.names()), pre),
        num_attention_heads=shape("layers.0.self_attn.q_proj.weight")[0] // head_dim, head_dim=head_dim,
        num_key_value_heads=shape("layers.0.self_attn.k_proj.weight")[0] // head_dim,
        intermediate_size=shape("layers.0.mlp.up_proj.weight")[0], vocab_size=shape("embed_tokens.weight")[0],
        rope_parameters={"rope_type": "default", "rope_theta": 5000000.0}, rms_norm_eps=1e-6)
    config._attn_implementation = "sdpa"
    device, dtype = SESSION.device, SESSION.dtype
    rotary = Qwen3RotaryEmbedding(config).to(device)
    ids = [tok(TEMPLATE.format(p))["input_ids"] for p in prompts]
    rows = {i: mf.rows(pre + "embed_tokens.weight", i, i + 1)[0] for i in sorted({i for x in ids for i in x})}
    hidden = [torch.stack([rows[i] for i in x])[None].to(device, dtype) for x in ids]
    where = [rotary(h, torch.arange(h.shape[1], device=device)[None]) for h in hidden]
    for n in range(config.num_hidden_layers):
        with torch.device("meta"):
            layer = Qwen3DecoderLayer(config, n)
        layer.load_state_dict({k: stream.load_tensor(mf, f"{pre}layers.{n}.{k}", device, dtype) for k in layer.state_dict()},
                              assign=True)
        layer.eval()
        for i, h in enumerate(hidden):
            T = h.shape[1]
            mask = torch.full((T, T), float("-inf"), device=device, dtype=dtype).triu(1)[None, None]
            out = layer(h, attention_mask=mask, position_embeddings=where[i])
            hidden[i] = out[0] if isinstance(out, tuple) else out
        del layer
    mf.close()
    # the transformer was trained on the last layer's output BEFORE the final norm
    out = [(h[0, drop:].cpu(), [tok.decode([j]) for j in x[drop:]]) for h, x in zip(hidden, ids)]
    del hidden, where, rotary
    gc.collect()
    if _gpu():
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- VAE
_VAE: tuple | None = None               # (path, model on the CPU)


@torch.no_grad()
def decode(latent: torch.Tensor) -> torch.Tensor:
    """(channels, h, w) -> picture (3, 16h, 16w) in [-1, 1] on the CPU."""
    global _VAE
    with SESSION.lock:
        _require()
        path = SESSION._dit["parts"]["vae"]
        if _VAE is None or _VAE[0] != path:
            from . import image_vae
            _VAE = path, image_vae.load_file(Path(path), "bfloat16" if SESSION.dtype == torch.bfloat16 else "float32")
        vae = _VAE[1]
        c = latent.shape[0]
        mean, std = (torch.tensor(v if len(v) == c else [d] * c, dtype=torch.float32).view(c, 1, 1)
                     for v, d in ((vae.config.latents_mean, 0.0), (vae.config.latents_std, 1.0)))
        z = (latent.float() * std + mean)[None, :, None]
        _offload()
        try:
            vae.to(SESSION.device)
            y = vae.decode(z.to(SESSION.device, SESSION.dtype)).sample[0, :3, 0].float().cpu()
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
    xs: torch.Tensor            # (steps+1, channels, h, w) float32: xs[0] = the noise
    x0s: torch.Tensor           # (steps, channels, h, w): the clean latent predicted at every step
    tokens: list[str]           # the prompt tokens the transformer sees
    grid: tuple[int, int]
    emb: torch.Tensor           # (T, width)
    neg: torch.Tensor | None    # the negative prompt's, when guidance > 1
    edits: list                 # the Stack items it was made with
    seconds: float = 0.0
    step_seconds: float = 0.0   # per denoising step, without reading the text encoder
    plain: torch.Tensor | None = None       # the finished latent without the Stack, when asked for


LAST: Run | None = None
VERSION = 0                     # bumped whenever LAST changes (clients key their image caches on it)
_PNG: dict = {}


def reset():
    """A model was loaded or unloaded."""
    global LAST, VERSION, _VAE
    LAST, _VAE = None, None
    _PNG.clear()
    _TEXT.clear()
    VERSION += 1


def _require():
    SESSION.require()
    if SESSION.kind != "dit":
        raise ValueError("this needs a text-to-image transformer (Qwen-Image 2.1)")


def _call(x: torch.Tensor, t: torch.Tensor, emb: torch.Tensor, grid: tuple) -> torch.Tensor:
    """One call of the transformer. x: (1, tokens, channels); t in [0, 1000]."""
    h, w = grid
    emb = emb[None].to(SESSION.device, SESSION.dtype)
    mask = torch.cat([torch.zeros(1, emb.shape[1], dtype=torch.bool), torch.ones(1, h * w // 4, dtype=torch.bool)], 1)
    return SESSION.model(hidden_states=x, encoder_hidden_states=emb,
                         timestep=t.to(SESSION.device).expand(1).to(SESSION.dtype) / 1000, img_shapes=[[(1, h, w)]],
                         img_mask=mask.to(SESSION.device), return_dict=False)[0][:, -h * w:]


def _scheduler(steps: int, n: int):
    from diffusers import FlowMatchEulerDiscreteScheduler
    sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, base_shift=.5, max_shift=1.15,
                                            base_image_seq_len=256, max_image_seq_len=4096)
    sched.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=.5 + (n - 256) * (.65 / 3840))
    sched.set_begin_index(0)
    return sched


def _loop(noise, emb, neg, grid, steps, guidance, use_stack, extra, todo):
    sched = _scheduler(steps, grid[0] * grid[1])
    x = noise.to(SESSION.device)
    xs, x0s = [noise.float()], []
    act = SESSION.ACT
    try:
        for s in todo(range(steps)):
            act.update(step=s, n_steps=steps)
            t = sched.timesteps[s]
            with STACK.run(use_stack=use_stack, extra=extra, step=s):
                v = _call(x, t, emb, grid)
            if neg is not None:
                with STACK.run(use_stack=use_stack, extra=extra, step=s, cond_len=len(emb)):
                    u = _call(x, t, neg, grid)
                v = u + guidance * (v - u)
            x0s.append((x.float() - float(sched.sigmas[s]) * v.float()).cpu())
            x = sched.step(v, t, x, return_dict=False)[0]
            xs.append(x.float().cpu())
    finally:
        act.pop("step", None)
        act.pop("n_steps", None)

    def maps(items):                                    # (1, tokens, channels) each -> (n, channels, h, w)
        y = torch.cat(items)
        return y.transpose(1, 2).reshape(len(items), -1, *grid)

    return maps(xs), maps(x0s), [float(t) for t in sched.timesteps]


@torch.no_grad()
def sample(prompt: str, negative: str = "", size: int = 256, steps: int = 12, guidance: float = 4.0, seed: int = 0,
           use_stack: bool = True, extra: list[Intervention] | None = None, progress=None, keep: bool = False,
           plain: bool = False) -> Run:
    """A seeded run. With an empty Stack it equals diffusers' QwenImage21Pipeline at the same seed and settings.
    progress(iterable, total=, desc=) as in core/diffusion.py. plain: also run without the Stack, into Run.plain."""
    global LAST, VERSION
    with SESSION.lock:
        _require()
        if size not in SIZES:
            raise ValueError(f"size must be {SIZES.start}..{SIZES[-1]} and a multiple of {SIZES.step}, got {size}")
        if not 1 <= steps <= 100:
            raise ValueError(f"steps must be 1..100, got {steps}")
        start = time.time()
        cfg = guidance > 1
        texts = encode([prompt] + ([negative] if cfg else []))
        emb, tokens = texts[0]
        neg = texts[1][0] if cfg else None
        grid = (size // PATCH, size // PATCH)
        _place()
        channels = SESSION.model.config.in_channels
        noise = torch.randn((1, 1, channels, *grid), generator=torch.Generator().manual_seed(int(seed)), dtype=SESSION.dtype)
        noise = noise.reshape(1, channels, -1).transpose(1, 2)
        edits = [i.describe() for i in STACK.stack if i.enabled] if use_stack else []
        edits += [i.describe() for i in extra or []]

        def todo(desc):
            return (lambda r: r) if progress is None else (lambda r: progress(r, total=len(r), desc=desc))

        begin = time.time()
        xs, x0s, timesteps = _loop(noise, emb, neg, grid, steps, guidance, use_stack, extra, todo("denoising"))
        run = Run(prompt, negative, size, steps, float(guidance), int(seed), bool(use_stack), timesteps, xs, x0s, tokens,
                  grid, emb, neg, edits)
        run.step_seconds = round((time.time() - begin) / steps, 2)
        if plain and edits:
            run.plain = _loop(noise, emb, neg, grid, steps, guidance, False, None, todo("without the Stack"))[0][-1]
        run.seconds = round(time.time() - start, 1)
        if keep:
            LAST = run
            VERSION += 1
            _PNG.clear()
            if SESSION._dit["grid"] != grid:
                from . import structure
                SESSION._dit["grid"] = grid
                structure._CACHE.clear()                # it holds the grid
        return run


def current() -> Run:
    _require()
    if LAST is None:
        raise ValueError("no picture yet: run Text to image first")
    return LAST


def _replay(step: int, which: str, use_stack: bool | None, capture=None, hooks=()):
    """One model call as the last run made it at `step`, under the Stack."""
    run = current()
    if not 0 <= step < run.steps:
        raise ValueError(f"step {step} out of range 0..{run.steps - 1}")
    if which not in ("cond", "uncond"):
        raise ValueError("which must be cond or uncond")
    if which == "uncond" and run.neg is None:
        raise ValueError("this run had no uncond call (guidance 1 or less)")
    _place()
    x = run.xs[step].flatten(1).T[None].to(SESSION.device, SESSION.dtype)
    t = torch.tensor(run.timesteps[step], dtype=torch.float32)
    handles = []
    try:
        with STACK.run(use_stack=run.use_stack if use_stack is None else use_stack, step=step, capture=capture,
                       cond_len=len(run.emb) if which == "uncond" else None) as cap:
            handles = [mod.register_forward_pre_hook(fn, with_kwargs=True) for mod, fn in hooks]
            _call(x, t, run.emb if which == "cond" else run.neg, run.grid)
    finally:
        for h in handles:
            h.remove()
    return cap


@torch.no_grad()
def features(step: int, pairs: list[tuple[int, str]], which: str = "cond", use_stack: bool | None = None) -> dict:
    """Captured after the edits: {(block, site): (tokens, width)}; the prompt tokens come first, then the picture's."""
    with SESSION.lock:
        _require()
        pairs = [(int(l), s) for l, s in pairs]
        for l, s in pairs:
            SESSION.module_for(l, s)                    # a clear error before anything runs
        cap = _replay(step, which, use_stack, capture=pairs)
        return {p: cap[p][0][0] for p in pairs}


@torch.no_grad()
def maps(step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """RMS of what each block adds to the stream: (blocks, h, w) for the picture tokens, (blocks, prompt tokens)."""
    with SESSION.lock:
        run = current()
        n, T = SESSION.n_layers, len(run.emb)
        before, out = [None] * n, [None] * n

        def pre(h, l):
            before[l] = h.detach()

        def post(h, l):
            out[l] = (h.float() - before[l].float()).pow(2).mean(-1).sqrt()[0].cpu()
            before[l] = None

        taps = [(l, site, lambda h, l=l, fn=fn: fn(h, l)) for l in range(n) for site, fn in (("resid_pre", pre), ("resid_post", post))]
        _replay(step, "cond", None, capture=taps)
        rms = torch.stack(out)
        return rms[:, T:].reshape(n, *run.grid), rms[:, :T]


@torch.no_grad()
def attention(step: int, layers: list[int], tokens: list[int] | None = None, per_block: bool = False) -> dict:
    """How much each picture token looks at each prompt token, mean over heads and blocks: maps (len(tokens), h, w);
    per_block: one set per block of `layers`, (len(layers), len(tokens), h, w). One model call either way."""
    from diffusers.models.transformers.transformer_qwenimage21 import apply_rotary_emb_qwen
    with SESSION.lock:
        run = current()
        T = len(run.emb)
        tokens = list(range(T)) if tokens is None else [int(t) for t in tokens]
        if any(not 0 <= t < T for t in tokens):
            raise ValueError(f"prompt tokens are 0..{T - 1}")
        if not layers or any(not 0 <= l < SESSION.n_layers for l in layers):
            raise ValueError(f"blocks are 0..{SESSION.n_layers - 1}")
        seen: dict = {}                                     # attention module -> (picture tokens, len(tokens))

        def look(attn, args, kwargs):
            h, rope = kwargs["hidden_states"], kwargs["rotary_emb"]

            def heads(x, norm, where):
                x = norm(x.unflatten(-1, (attn.heads, -1))).to(x.dtype)
                return apply_rotary_emb_qwen(x, where, use_real=False)[0].transpose(0, 1).float()     # (heads, tokens, d)

            # picture tokens see the whole sequence, so no mask is needed
            q = heads(attn.to_q(h[:, T:]), attn.norm_q, rope[T:])
            k = heads(attn.to_k(h), attn.norm_k, rope)
            part = 0
            for a in range(0, attn.heads, 8):
                p = torch.softmax(q[a:a + 8] @ k[a:a + 8].transpose(1, 2) / math.sqrt(q.shape[-1]), -1)
                part = part + p[:, :, tokens].sum(0)
            seen[attn] = (part / attn.heads).cpu()

        blocks = SESSION.layers
        _replay(step, "cond", None, hooks=[(blocks[l].attn, look) for l in layers])
        maps = torch.stack([seen[blocks[l].attn].T for l in layers]).reshape(len(layers), len(tokens), *run.grid)
        return {"tokens": run.tokens, "h": run.grid[0], "w": run.grid[1], "maps": maps if per_block else maps.mean(0)}


# ---------------------------------------------------------------- results
def frame(step: int = -1, which: str = "x") -> bytes | None:
    """PNG of the noisy latent (x), the predicted picture (x0) or the run without the Stack (plain; None if not made).
    step -1 = the finished picture."""
    with SESSION.lock:
        run = current()
        if which == "plain":
            latent, step = run.plain, -1
        elif which in ("x", "x0"):
            frames = run.xs if which == "x" else run.x0s
            if not -1 <= step < len(frames):
                raise ValueError(f"step must be -1..{len(frames) - 1}")
            latent = frames[step]
        else:
            raise ValueError("which must be x, x0 or plain")
        if latent is None:
            return None
        key = (VERSION, step, which)
        if key not in _PNG:
            if len(_PNG) > 256:
                _PNG.clear()
            _PNG[key] = png_bytes(to_uint8(decode(latent)))
        return _PNG[key]


def state() -> dict:
    r = LAST
    if r is None:
        return {"run": None, "version": VERSION}
    keep = ("prompt", "negative", "size", "steps", "guidance", "seed", "tokens", "timesteps", "edits", "seconds", "step_seconds")
    return {"run": {**{k: getattr(r, k) for k in keep}, "grid": list(r.grid)}, "version": VERSION}
