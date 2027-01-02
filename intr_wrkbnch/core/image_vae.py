"""Image VAEs (the VAE of an image model): the units the workbench calls layers, loading from a folder or from one file,
and the current picture: input -> encoder -> latent -> decoder -> picture, both run under the Stack.
See docs/PLAN_1.3.1.md. diffusers is imported only when an image VAE is used."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

import numpy as np
import torch

from .diffusion import Unit, to_uint8
from .hfcache import read_json
from .hooks import STACK, Intervention
from .session import SESSION

CLASSES = ("AutoencoderKL", "AutoencoderKLFlux2", "AutoencoderKLQwenImage21")
QWEN = "AutoencoderKLQwenImage21"
SIZE = 256                  # the picture size the unit shapes refer to before a picture was run
_MEASURE = 64               # the picture size used to measure the shapes at load


# ---------------------------------------------------------------- loading
def find(ref: str) -> tuple[str, str] | None:
    """(subfolder, class name) when `ref` (folder or repo id) is an image VAE: config at the root, or vae/ of a pipeline
    that has no UNet; None otherwise."""
    cfg = read_json(ref, "config.json")
    if cfg is not None:
        return ("", cfg["_class_name"]) if cfg.get("_class_name") in CLASSES else None
    if read_json(ref, "model_index.json") is None or read_json(ref, "unet/config.json") is not None:
        return None
    cfg = read_json(ref, "vae/config.json") or {}
    return ("vae", cfg["_class_name"]) if cfg.get("_class_name") in CLASSES else None


def _dtype(cls: str, dtype: str) -> torch.dtype:
    if cls == QWEN:
        return getattr(torch, dtype)
    return torch.float16 if dtype == "float16" else torch.float32        # bfloat16 is the text default, not a request


def load_folder(ref: str, sub: str, cls: str, dtype: str) -> torch.nn.Module:
    import diffusers
    model, info = getattr(diffusers, cls).from_pretrained(ref, torch_dtype=_dtype(cls, dtype), output_loading_info=True,
                                                          **({"subfolder": sub} if sub else {}))
    if info["missing_keys"]:
        raise ValueError(f"the weights lack {len(info['missing_keys'])} tensor(s), e.g. {sorted(info['missing_keys'])[:3]}")
    return model


def load_file(path: Path, dtype: str) -> torch.nn.Module:
    """One .safetensors file in a known layout. The config comes from the tensor shapes; every tensor must land."""
    import diffusers
    from safetensors.torch import load_file as read
    cls, sd = _to_diffusers(read(str(path)))
    video = [k for k, v in sd.items() if v.dim() == 5]
    if video:
        raise ValueError(f"{video[0]} has a time dimension: this is a video VAE, which is not supported")
    try:
        cfg = _qwen_config(sd) if cls == QWEN else _kl_config(sd, flux2=cls == "AutoencoderKLFlux2")
    except KeyError as e:
        raise ValueError(f"the file lacks the tensor {e.args[0]}") from None
    with torch.device("meta"):
        model = getattr(diffusers, cls)(**cfg)
    want = model.state_dict()
    missing, extra = sorted(set(want) - set(sd)), sorted(set(sd) - set(want))
    wrong = [f"{k} is {tuple(sd[k].shape)}, expected {tuple(want[k].shape)}" for k in want if k in sd and sd[k].shape != want[k].shape]
    if missing or extra or wrong:
        parts = [f"{len(x)} {what}, e.g. {', '.join(x[:3])}" for what, x in
                 (("missing tensor(s)", missing), ("unexpected tensor(s)", extra), ("wrong shape(s)", wrong)) if x]
        raise ValueError(f"the tensors do not fit {cls}: {'; '.join(parts)}")
    dt = _dtype(cls, dtype)                          # copy: nothing keeps pointing into the file
    model.load_state_dict({k: v.to(dt if v.is_floating_point() else v.dtype, copy=True) for k, v in sd.items()}, assign=True)
    return model.eval()


def _to_diffusers(sd: dict) -> tuple[str, dict]:
    """(class name, the file's tensors under diffusers names) for the layouts: Flux2, Flux2-small, Qwen-Image 2.1 and
    AutoencoderKL (diffusers or original names)."""
    if "bn.running_mean" in sd:
        if not any(k.startswith("encoder.down.") for k in sd):
            return "AutoencoderKLFlux2", sd
        bn = {k: v for k, v in sd.items() if k.startswith("bn.")}
        rest = {k.replace("encoder.quant_conv", "quant_conv").replace("decoder.post_quant_conv", "post_quant_conv"): v
                for k, v in sd.items() if k not in bn}
        return "AutoencoderKLFlux2", {**_from_ldm(rest), **bn}
    if "decoder.middle.0.residual.0.gamma" in sd:
        return QWEN, _from_qwen(sd)
    if "decoder.mid_block.resnets.0.norm1.gamma" in sd:
        return QWEN, sd
    if any(k.endswith("decoder.mid.block_1.conv1.weight") for k in sd):
        return "AutoencoderKL", _from_ldm(sd)
    if "decoder.mid_block.resnets.0.conv1.weight" in sd:
        return "AutoencoderKL", sd
    raise ValueError("not a known image VAE layout (Flux2, Flux2-small, Qwen-Image 2.1 or AutoencoderKL); only such a VAE "
                     "file or a Qwen-Image 2.1 or MOSS-Image model file can be run")


def _from_ldm(sd: dict) -> dict:
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
    n = len({m.group(1) for k in sd if (m := re.search(r"encoder\.down\.(\d+)\.", k))})
    new = convert_ldm_vae_checkpoint(dict(sd), {"down_block_types": [None] * n, "up_block_types": [None] * n})
    used = {v.data_ptr() for v in new.values()}
    left = [k for k, v in sd.items() if v.data_ptr() not in used]
    if left:
        raise ValueError(f"{len(left)} tensor(s) of the file have no place in the model, e.g. {', '.join(left[:3])}")
    return new


def _from_qwen(sd: dict) -> dict:
    """The original Qwen-Image 2.1 names -> diffusers names; its 3-D convolutions have one frame, which is dropped."""
    new = {}
    for k, v in sd.items():
        k = re.sub(r"^conv1\.", "quant_conv.", k)
        k = re.sub(r"^conv2\.", "post_quant_conv.", k)
        k = re.sub(r"^(en|de)coder\.conv1\.", r"\1coder.conv_in.", k)
        k = k.replace("coder.head.0.", "coder.norm_out.").replace("coder.head.2.", "coder.conv_out.")
        for i, name in enumerate(("resnets.0", "attentions.0", "resnets.1")):
            k = k.replace(f".middle.{i}.", f".mid_block.{name}.")
        m = re.match(r"(encoder|decoder)\.(down|up)samples\.(\d+)\.(?:down|up)samples\.(\d+)\.(.*)", k)
        if m:
            side, way, i, j, rest = m.groups()
            where = f"{way}sampler" if rest.startswith(("resample", "time_conv")) else f"resnets.{j}"
            k = f"{side}.{way}_blocks.{i}.{where}.{rest}"
        for old, name in (("residual.0.", "norm1."), ("residual.2.", "conv1."), ("residual.3.", "norm2."),
                          ("residual.6.", "conv2."), ("shortcut.", "conv_shortcut.")):
            k = k.replace("." + old, "." + name)
        new[k] = v.squeeze(2) if v.dim() == 5 and v.shape[2] == 1 else v
    return new


def _count(sd: dict, name: str) -> int:
    n = 0
    while name.format(n) in sd:
        n += 1
    return n


def _kl_config(sd: dict, flux2: bool) -> dict:
    n = _count(sd, "encoder.down_blocks.{}.resnets.0.conv1.weight")
    widths = [sd[f"encoder.down_blocks.{i}.resnets.0.conv1.weight"].shape[0] for i in range(n)]
    cfg = {"in_channels": sd["encoder.conv_in.weight"].shape[1], "out_channels": sd["decoder.conv_out.weight"].shape[0],
           "latent_channels": sd["decoder.conv_in.weight"].shape[1], "block_out_channels": widths,
           "down_block_types": ["DownEncoderBlock2D"] * n, "up_block_types": ["UpDecoderBlock2D"] * n,
           "layers_per_block": _count(sd, "encoder.down_blocks.0.resnets.{}.conv1.weight"),
           "use_quant_conv": "quant_conv.weight" in sd, "use_post_quant_conv": "post_quant_conv.weight" in sd,
           "mid_block_add_attention": "encoder.mid_block.attentions.0.to_q.weight" in sd}
    if flux2:                                                    # its decoder may be narrower than its encoder
        cfg["decoder_block_out_channels"] = [sd[f"decoder.up_blocks.{i}.resnets.0.conv1.weight"].shape[0] for i in range(n)][::-1]
    return cfg


def _qwen_config(sd: dict) -> dict:
    n = _count(sd, "encoder.down_blocks.{}.resnets.0.conv1.weight")
    base = sd["encoder.conv_in.weight"].shape[0]
    mult = [sd[f"encoder.down_blocks.{i}.resnets.0.conv2.weight"].shape[0] // base for i in range(n)]
    return {"base_dim": base, "decoder_base_dim": sd["decoder.conv_in.weight"].shape[0] // mult[-1],
            "z_dim": sd["decoder.conv_in.weight"].shape[1], "dim_mult": mult,
            "num_res_blocks": _count(sd, "encoder.down_blocks.0.resnets.{}.conv1.weight"),
            "temperal_downsample": [f"encoder.down_blocks.{i}.downsampler.time_conv.weight" in sd for i in range(n - 1)],
            "in_channels": sd["encoder.conv_in.weight"].shape[1], "out_channels": sd["decoder.conv_out.weight"].shape[0],
            "scale_factor_spatial": 2 ** (n - 1)}


# ---------------------------------------------------------------- units
def build_units(model) -> list[Unit]:
    """Encoder units then decoder units, in execution order. Shapes are measured with one small encode and decode."""
    qwen = type(model).__name__ == QWEN
    if qwen and not model.config.is_residual:
        raise ValueError("only the residual Qwen-Image 2.1 VAE is supported")
    units: list[Unit] = []
    n = len(model.encoder.down_blocks)

    def add(label, stage, level, type_, parts):
        units.append(Unit({k: v for k, v in parts.items() if v[1] is not None}, {"label": label, "stage": stage, "level": level, "type": type_}))

    def resnet_unit(label, stage, level, path, resnet, attn_path=None, attn=None):
        add(label, stage, level, "res+attn" if attn is not None else "res", {"resnet": (path, resnet), "attn": (attn_path, attn)})

    def blocks(side, stage, letter):
        mod = getattr(model, side)
        way = "down" if side == "encoder" else "up"
        for i, blk in enumerate(getattr(mod, f"{way}_blocks")):
            level = i if way == "down" else n - 1 - i
            path = f"{side}.{way}_blocks.{i}"
            attns = getattr(blk, "attentions", None)
            for j, r in enumerate(blk.resnets):
                resnet_unit(f"{letter}{level if way == 'down' else i}.{j}", stage, level, f"{path}.resnets.{j}", r,
                            f"{path}.attentions.{j}", attns[j] if attns else None)
            one = getattr(blk, f"{way}sampler", None)
            many = getattr(blk, f"{way}samplers", None)
            sampler, sp = (one, f"{path}.{way}sampler") if one is not None else (many[0] if many else None, f"{path}.{way}samplers.0")
            if sampler is not None:
                add(f"{letter}{i} {way}", stage, level, way, {"sampler": (sp, sampler)})

    def middle(side, stage, letter):
        mid = getattr(model, side).mid_block
        attns = mid.attentions
        for j, r in enumerate(mid.resnets):
            resnet_unit(f"{letter}.mid{j}", stage, n - 1, f"{side}.mid_block.resnets.{j}", r,
                        f"{side}.mid_block.attentions.{j}", attns[j] if j < len(attns) else None)

    def ends(side):
        mod = getattr(model, side)
        norm = "norm_out" if qwen else "conv_norm_out"
        return {"norm_out": (f"{side}.{norm}", getattr(mod, norm)), "conv_out": (f"{side}.conv_out", mod.conv_out)}

    add("E.in", "enc", 0, "in", {"conv_in": ("encoder.conv_in", model.encoder.conv_in)})
    blocks("encoder", "enc", "E")
    middle("encoder", "enc", "E")
    add("E.out", "enc", n - 1, "out", {**ends("encoder"), "quant_conv": ("quant_conv", model.quant_conv)})
    add("D.in", "dec", n - 1, "in", {"post_quant_conv": ("post_quant_conv", model.post_quant_conv),
                                     "conv_in": ("decoder.conv_in", model.decoder.conv_in)})
    middle("decoder", "dec", "D")
    blocks("decoder", "dec", "D")
    add("D.out", "dec", 0, "out", ends("decoder"))
    _measure(model, units)
    for u in units:
        attn = getattr(u, "attn", None)
        sites = ["block_in", "block_out"]
        if hasattr(u, "resnet"):
            sites += ["res_out", "res_neurons"]
        if attn is not None:
            sites += ["attn_out", "attn_heads"]
        u.meta.update(skip_ch=0, heads=None if attn is None else int(getattr(attn, "heads", 1)), sites=sites)
    set_size(units, SIZE)
    return units


@torch.no_grad()
def roundtrip(model, size: int):
    """One encode and decode of a black square (for shapes and the structure trace)."""
    p = next(model.parameters())
    x = torch.zeros(1, model.config.in_channels, size, size, device=p.device, dtype=p.dtype)
    if type(model).__name__ == QWEN:
        x = x[:, :, None]
    model.decode(model.encode(x).latent_dist.mode())


def _measure(model, units: list[Unit]):
    p = next(model.parameters())
    if p.device.type == "cpu" and p.dtype != torch.float32:       # half precision on the CPU takes minutes: an empty twin has the same shapes
        with torch.device("meta"):
            twin = type(model).from_config(model.config)
        for u, t in zip(units, build_units(twin)):
            u.meta.update(ch_in=t.meta["ch_in"], ch_out=t.meta["ch_out"])
            u.base_in, u.base = t.base_in, t.base
        return
    handles = []
    for u in units:
        def pre(mod, args, u=u):
            u.meta["ch_in"], u.base_in = args[0].shape[1], tuple(args[0].shape[-2:])

        def post(mod, args, out, u=u):
            u.meta["ch_out"], u.base = out.shape[1], tuple(out.shape[-2:])
        handles += [u.first.register_forward_pre_hook(pre), u.last.register_forward_hook(post)]
    try:
        roundtrip(model, _MEASURE)
    finally:
        for h in handles:
            h.remove()


def set_size(units: list[Unit], size: int):
    """The shapes in the unit meta, for a square picture of `size` pixels."""
    for u in units:
        m = u.meta
        m["hw"], m["hw_in"] = (tuple(v * size // _MEASURE for v in s) for s in (u.base, u.base_in))
        m["res"], m["res_in"] = m["hw"][0], m["hw_in"][0]


def latent_after() -> int:
    """The index of the last encoder unit."""
    return max(i for i, u in enumerate(SESSION.layers) if u.meta["stage"] == "enc")


def factor() -> int:
    """Pixels per latent cell, one side."""
    return _MEASURE // SESSION.layers[latent_after()].base[0]


def latent_shape(size: int | None = None) -> dict:
    size = size or (LAST.x.shape[-1] if LAST is not None else SIZE)
    return {"c": SESSION.layers[latent_after() + 1].first.in_channels, "h": size // factor(), "w": size // factor()}


# ---------------------------------------------------------------- running
@dataclass
class Run:                      # everything on CPU, float32
    x: torch.Tensor             # (1, 3, H, W) in [-1, 1]
    name: str
    sampled: bool
    seed: int
    mean: torch.Tensor          # (1, c, h, w)
    std: torch.Tensor
    z0: torch.Tensor            # the latent before the edits: the mean, or one sample
    z: torch.Tensor             # the latent after the edits
    plain: torch.Tensor         # (1, 3, H, W): no Stack, no latent edits
    edited: torch.Tensor        # with both
    edits: list
    stack_key: str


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
    if SESSION.kind != "image_vae":
        raise ValueError("this needs an image VAE")


def current() -> Run:
    _require()
    if LAST is None:
        raise ValueError("no picture yet: run Encode picture first")
    return LAST


def _readable_oom(fn):
    @wraps(fn)
    def wrapper(x, *args, **kwargs):
        try:
            return fn(x, *args, **kwargs)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() and "can't allocate memory" not in str(e):
                raise
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            raise RuntimeError("out of memory in the image VAE: lower the size, free GPU memory or load the model on the CPU") from e
    return wrapper


@_readable_oom
@torch.no_grad()
def encode(x: torch.Tensor, use_stack: bool = True, extra: list[Intervention] | None = None, capture=None):
    """x: (1, 3, H, W) in [-1, 1] -> (mean, std, captured); mean and std are (1, c, h, w) on the CPU."""
    model = SESSION.model
    c = model.config.in_channels
    if c > x.shape[1]:                                      # an alpha channel, fully opaque
        x = torch.cat([x, x.new_ones(x.shape[0], c - x.shape[1], *x.shape[2:])], 1)
    x = (x.mean(1, keepdim=True) if c == 1 else x).to(SESSION.device, SESSION.dtype)
    if type(model).__name__ == QWEN:
        x = x[:, :, None]
    with STACK.run(use_stack=use_stack, extra=extra, capture=capture) as cap:
        d = model.encode(x).latent_dist
    mean, std = (t.float().cpu() for t in (d.mean, d.std))
    return (mean[:, :, 0], std[:, :, 0], cap) if mean.dim() == 5 else (mean, std, cap)


@_readable_oom
@torch.no_grad()
def decode(z: torch.Tensor, use_stack: bool = True, extra: list[Intervention] | None = None, capture=None):
    """z: (1, c, h, w) -> (picture (1, 3, H, W) on the CPU, captured)."""
    model = SESSION.model
    z = z.to(SESSION.device, SESSION.dtype)
    if type(model).__name__ == QWEN:
        z = z[:, :, None]
    with STACK.run(use_stack=use_stack, extra=extra, capture=capture) as cap:
        y = model.decode(z).sample
    y = y.float().cpu()
    y = y[:, :, 0] if y.dim() == 5 else y
    return y[:, :3].expand(-1, 3, -1, -1).contiguous(), cap


def load_picture(file: str, size: int) -> tuple[torch.Tensor, str]:
    """An uploaded file or a local path -> the centre square at `size` pixels (rounded down to whole latent cells)."""
    from PIL import Image

    from . import db
    f = file.strip()
    if not f:
        raise ValueError("choose a picture: upload one or give a file path")
    up = db.DATA / "uploads" / f
    path = up if up.is_file() else Path(f)
    if not path.is_file():
        raise ValueError(f"no uploaded file or local path {f!r}")
    size = size // factor() * factor()
    with Image.open(path) as im:
        im = im.convert("RGB")
        side = min(im.size)
        left, top = (im.width - side) // 2, (im.height - side) // 2
        im = im.crop((left, top, left + side, top + side)).resize((size, size), Image.LANCZOS)
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].float() / 127.5 - 1
    return x, path.name


def run(x: torch.Tensor, name: str, sample: bool = False, seed: int = 0, edits: list | None = None) -> Run:
    """Encode and decode one picture under the current Stack, with the latent edits, and keep it as the current one."""
    global LAST, VERSION
    with SESSION.lock:
        _require()
        edits = list(edits or [])
        key, active = _stack_key(), any(i.enabled for i in STACK.stack)
        mean, std, _ = encode(x)
        noise = _noise(mean.shape, sample, seed)
        z0 = mean + std * noise
        z = apply_edits(z0, edits)
        if active:
            pm, ps, _ = encode(x, use_stack=False)
            plain = decode(pm + ps * noise, use_stack=False)[0]
        else:
            plain = decode(z0, use_stack=False)[0]
        edited = decode(z)[0] if active or edits else plain
        if LAST is None or LAST.x.shape != x.shape:
            from . import structure
            set_size(SESSION.layers, x.shape[-1])
            structure._CACHE.clear()                    # it holds the unit shapes
        LAST = Run(x, name, bool(sample), int(seed), mean, std, z0, z, plain, edited, edits, key)
        VERSION += 1
        return LAST


def features(pairs: list[tuple[int, str]], use_stack: bool = True) -> dict:
    """The current picture through the encoder / latent through the decoder, captured after the edits: {(unit, site): (C, H, W)}."""
    with SESSION.lock:
        r = current()
        pairs = [(int(l), s) for l, s in pairs]
        for l, s in pairs:
            SESSION.module_for(l, s)                    # a clear error before anything runs
        last = latent_after()
        cap = {}
        if any(l <= last for l, _ in pairs):
            cap.update(encode(r.x, use_stack=use_stack, capture=[p for p in pairs if p[0] <= last])[2])
        if any(l > last for l, _ in pairs):
            cap.update(decode(r.z, use_stack=use_stack, capture=[p for p in pairs if p[0] > last])[1])
        out = {}
        for l, s in pairs:
            h = cap[(l, s)][0][0]
            if h.dim() == 2:                            # attention: (H*W, C)
                h = h.T.reshape(h.shape[1], *SESSION.layers[l].meta["hw"])
            out[(l, s)] = h
        return out


def _noise(shape, sample: bool, seed: int):
    return torch.randn(shape, generator=torch.Generator().manual_seed(int(seed))) if sample else 0


def latent_now(r: Run, extra: list[Intervention] | None = None) -> torch.Tensor:
    """The current picture's latent under the Stack as it is now (plus `extra`), without the latent edits."""
    mean, std, _ = encode(r.x, extra=extra)
    return mean + std * _noise(mean.shape, r.sampled, r.seed)


# ---------------------------------------------------------------- latent edits
def indices(spec: str, n: int, what: str) -> list[int]:
    """'' = all | '3' | '3,7-9' (both ends included)."""
    out = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m or not int(m.group(1)) <= int(m.group(2) or m.group(1)) < n:
            raise ValueError(f"{what} must look like 3,7-9 inside 0-{n - 1} (blank = all), got {spec!r}")
        out |= set(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
    return sorted(out) or list(range(n))


def apply_edits(z: torch.Tensor, edits: list[dict]) -> torch.Tensor:
    """z: (1, c, h, w). Each edit: {mode, channels, factor | value | rows, cols | strength, seed, text}."""
    if not edits:
        return z
    base, z = z, z.clone()
    _, c, h, w = z.shape
    for e in edits:
        ch = indices(e.get("channels", ""), c, "channels")
        if e["mode"] == "scale":
            z[:, ch] *= e["factor"]
        elif e["mode"] == "set":
            z[:, ch] = e["value"]
        elif e["mode"] == "blank":
            rows, cols = indices(e.get("rows", ""), h, "rows"), indices(e.get("cols", ""), w, "cols")
            z[np.ix_([0], ch, rows, cols)] = 0
        elif e["mode"] == "noise":
            g = torch.Generator().manual_seed(int(e["seed"]))
            z[:, ch] += e["strength"] * base.std() * torch.randn((1, len(ch), h, w), generator=g)
        else:
            raise ValueError(f"unknown latent edit {e['mode']!r}")
    return z


# ---------------------------------------------------------------- results
def psnr(x: torch.Tensor, y: torch.Tensor) -> float:
    """dB between two pictures in [-1, 1] (y is clipped to that range first)."""
    return 10 * math.log10(4 / max(float((y.clamp(-1, 1) - x).pow(2).mean()), 1e-12))


def picture(which: str) -> np.ndarray:
    """(H, W, 3) uint8 of the current run: input | plain | edited | diff (|edited - plain|, brightest = largest)."""
    r = current()
    if which == "diff":
        d = (r.edited.clamp(-1, 1) - r.plain.clamp(-1, 1))[0].abs()
        return to_uint8(d / max(float(d.max()), 1e-8) * 2 - 1)
    return to_uint8({"input": r.x, "plain": r.plain, "edited": r.edited}[which][0])


def state() -> dict:
    r = LAST
    if r is None:
        return {"has_run": False, "picture": None, "size": None, "latent": latent_shape(), "sampled": False, "edits": [],
                "stale": False, "version": VERSION, "psnr": None, "psnr_edited": None}
    return {"has_run": True, "picture": r.name, "size": list(r.x.shape[-2:]), "latent": latent_shape(), "sampled": r.sampled,
            "edits": [{k: e[k] for k in ("text", "mode", "channels", "rows", "cols") if k in e} for e in r.edits], "stale": r.stack_key != _stack_key(), "version": VERSION,
            "psnr": psnr(r.x, r.plain), "psnr_edited": psnr(r.x, r.edited)}
