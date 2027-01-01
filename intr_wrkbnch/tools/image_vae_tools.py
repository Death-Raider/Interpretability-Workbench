"""Tools for image VAEs (docs/PLAN_1.3.1.md): a picture goes through the encoder into a latent and through the decoder back.

encode_picture   the reconstruction, its error and what the latent looks like
latent_edit      change channels or a region of the latent and decode again
latent_blend     walk from one picture's latent to another's
latent_channels  which latent channels the picture needs
image_vae_scan   switch each block off and measure how much the reconstruction changes
"""
from __future__ import annotations

import time
from typing import Literal

import torch
from pydantic import BaseModel, Field

from ..core import image_vae as V
from ..core import plots as P
from ..core.hooks import STACK, Intervention
from ..core.registry import tool
from ..core.session import SESSION
from .diffusion_tools import _picture, _rms, _strip

G = "Image VAE"

_PICTURE = {"choices": "uploads", "upload": True}
_SIZE = Field(256, ge=128, le=1024, description="the centre square of the picture is resized to this many pixels (128-1024); "
                                                "lower it if memory runs out")


def _active() -> int:
    return sum(i.enabled for i in STACK.stack)


def _pca_colours(z: torch.Tensor, size: int) -> torch.Tensor:
    """The first three principal components of a (c, h, w) latent as a (3, size, size) picture in [-1, 1]."""
    c, h, w = z.shape
    flat = z.reshape(c, -1).T
    flat = flat - flat.mean(0)
    _, vecs = torch.linalg.eigh(flat.T @ flat)
    comp = flat @ vecs.flip(1)[:, :3]                       # strongest first
    comp = torch.cat([comp, comp.new_zeros(comp.shape[0], 3 - comp.shape[1])], 1)
    lo, hi = comp.amin(0), comp.amax(0)
    img = ((comp - lo) / (hi - lo).clamp(min=1e-8) * 2 - 1).T.reshape(1, 3, h, w)
    return torch.nn.functional.interpolate(img, size=(size, size), mode="nearest")[0]


def _diff(a: torch.Tensor, b: torch.Tensor, title: str) -> dict:
    d = (a.clamp(-1, 1) - b.clamp(-1, 1)).abs()
    top = float(d.max())
    return _picture(d / max(top, 1e-8) * 2 - 1, f"{title} (brightest = {top:.3g})")


# ---------------------------------------------------------------- encode_picture
class EncodeIn(BaseModel):
    picture: str = Field("", description="an uploaded image (png, jpg, ...), or a local file path", json_schema_extra=_PICTURE)
    size: int = _SIZE
    sample: bool = Field(False, description="off: use the latent's mean. on: draw one sample (mean + std * noise)")
    seed: int = Field(0, ge=0, le=2**63 - 1, description="seed of the noise when sample is on")


@tool("encode_picture", G, "Encode picture",
      "Encode a picture into the latent and decode it again: reconstruction, error and the latent.", EncodeIn,
      long=True, kinds=("image_vae",))
def encode_picture(inp: EncodeIn, ctx):
    SESSION.require()
    t0 = time.time()
    x, name = V.load_picture(inp.picture, inp.size)
    r = V.run(x, name, sample=inp.sample, seed=inp.seed)
    size, z, edits = r.x.shape[-1], r.z[0], _active()
    c, h, w = z.shape
    db, db_plain = V.psnr(r.x, r.edited), V.psnr(r.x, r.plain)
    plots = [_picture(r.x[0], f"input ({name}, {size}x{size})"),
             _picture(r.edited[0].clamp(-1, 1), "reconstruction" + (" with the Stack" if edits else "")),
             _diff(r.edited[0], r.x[0], "|reconstruction - input|")]
    if edits:
        plots.append(_picture(r.plain[0].clamp(-1, 1), "reconstruction, plain (no Stack)"))
    plots.append(_picture(_pca_colours(z, size), "latent: first three principal components as colours"))
    text = (f"{name} at {size}x{size} -> latent of {c} channels, {h}x{w} -> picture again, {time.time() - t0:.1f} s. "
            f"PSNR {db:.2f} dB" + (f" with the Stack's {edits} edit(s), {db_plain:.2f} dB without" if edits else "") +
            f". The latent is {'one sample' if r.sampled else 'the mean'}: mean {float(z.mean()):.3g}, std {float(z.std()):.3g}.")
    rows = [[i, round(float(v.mean()), 4), round(float(v.std()), 4), round(float(v.min()), 4), round(float(v.max()), 4),
             round(float(r.std[0, i].mean()), 4)] for i, v in enumerate(z)]
    return {"text": text, "plots": plots, "table": P.table(["channel", "mean", "std", "min", "max", "posterior std"], rows),
            "data": {"psnr": db, "psnr_plain": db_plain, "size": size, "latent": {"c": c, "h": h, "w": w}, "picture": name,
                     "sampled": r.sampled, "stack_edits": edits, "latent_rms": z.flatten(1).pow(2).mean(1).sqrt().tolist()}}


# ---------------------------------------------------------------- latent_edit
class EditIn(BaseModel):
    mode: Literal["scale", "set", "blank", "noise", "clear", "again"] = Field("scale", json_schema_extra={"option_help": {
        "scale": "scale channels: multiply them by a factor. Fill: channels + factor.",
        "set": "set channels to one value. Fill: channels + value.",
        "blank": "blank a region: set a rectangle of latent cells to 0. Fill: rows + cols (+ channels).",
        "noise": "add noise. Fill: strength + seed (+ channels).",
        "clear": "remove all latent edits.",
        "again": "decode again with the same latent edits, for example after the Stack changed."}})
    channels: str = Field("0", description="latent channels, e.g. 3 or 3,7-9 (blank = all)",
                          json_schema_extra={"show_if": {"mode": ["scale", "set", "blank", "noise"]}})
    factor: float = Field(0.0, description="multiply the channels by this", json_schema_extra={"show_if": {"mode": ["scale"]}})
    value: float = Field(0.0, description="the value to write", json_schema_extra={"show_if": {"mode": ["set"]}})
    rows: str = Field("", description="latent rows, e.g. 0-7 (both ends included; blank = all)",
                      json_schema_extra={"show_if": {"mode": ["blank"]}})
    cols: str = Field("", description="latent columns, e.g. 8-15 (blank = all)", json_schema_extra={"show_if": {"mode": ["blank"]}})
    strength: float = Field(1.0, description="size of the noise, in standard deviations of the latent",
                            json_schema_extra={"show_if": {"mode": ["noise"]}})
    seed: int = Field(0, ge=0, le=2**63 - 1, description="seed of the noise", json_schema_extra={"show_if": {"mode": ["noise"]}})
    add_to_last: bool = Field(False, description="keep the earlier latent edits and add this one",
                              json_schema_extra={"show_if": {"mode": ["scale", "set", "blank", "noise"]}})


def _edit(inp: EditIn) -> dict:
    ch = f"channels {inp.channels.strip()}" if inp.channels.strip() else "all channels"
    e = {"mode": inp.mode, "channels": inp.channels}
    if inp.mode == "scale":
        e.update(factor=inp.factor, text=f"{ch} x{inp.factor:g}")
    elif inp.mode == "set":
        e.update(value=inp.value, text=f"{ch} = {inp.value:g}")
    elif inp.mode == "blank":
        e.update(rows=inp.rows, cols=inp.cols,
                 text=f"blank rows {inp.rows.strip() or 'all'}, cols {inp.cols.strip() or 'all'} of {ch}")
    else:
        e.update(strength=inp.strength, seed=inp.seed, text=f"noise x{inp.strength:g} (seed {inp.seed}) on {ch}")
    return e


@tool("latent_edit", G, "Edit latent", "Change the latent of the current picture and decode it again.", EditIn,
      long=True, kinds=("image_vae",))
def latent_edit(inp: EditIn, ctx):
    last = V.current()
    edits = [] if inp.mode == "clear" else last.edits if inp.mode == "again" else (last.edits if inp.add_to_last else []) + [_edit(inp)]
    r = V.run(last.x, last.name, sample=last.sampled, seed=last.seed, edits=edits)
    stack = _active()
    change = _rms(r.edited.clamp(-1, 1) - r.plain.clamp(-1, 1))
    db, db_plain = V.psnr(r.x, r.edited), V.psnr(r.x, r.plain)
    text = (f"Latent edit(s): {'; '.join(e['text'] for e in edits) or 'none'}. The picture changed by {change:.4g} RMS "
            f"(pixels run from -1 to 1); PSNR to the input {db_plain:.2f} -> {db:.2f} dB.")
    if stack:
        text += f" 'After' also has the Stack's {stack} edit(s); 'before' has none."
    return {"text": text, "plots": [_picture(r.plain[0].clamp(-1, 1), "before (plain)"),
                                    _picture(r.edited[0].clamp(-1, 1), "after"),
                                    _diff(r.edited[0], r.plain[0], "|after - before|")],
            "data": {"edits": [e["text"] for e in edits], "rms_difference": change, "psnr": db, "psnr_plain": db_plain,
                     "stack_edits": stack}}


# ---------------------------------------------------------------- latent_blend
class BlendIn(BaseModel):
    picture_a: str = Field("", description="the first picture (upload or file path)", json_schema_extra=_PICTURE)
    picture_b: str = Field("", description="the second picture", json_schema_extra=_PICTURE)
    steps: int = Field(5, ge=2, le=16, description="how many pictures in the strip, both ends included (2-16)")
    size: int = _SIZE


@tool("latent_blend", G, "Blend latents",
      "Walk from one picture's latent to another's, next to plain blending of the pixels.", BlendIn,
      long=True, kinds=("image_vae",))
def latent_blend(inp: BlendIn, ctx):
    SESSION.require()
    (a, na), (b, nb) = V.load_picture(inp.picture_a, inp.size), V.load_picture(inp.picture_b, inp.size)
    za, zb = V.encode(a)[0], V.encode(b)[0]
    ts = torch.linspace(0, 1, inp.steps).tolist()
    out = [V.decode(torch.lerp(za, zb, t))[0][0].clamp(-1, 1) for t in ctx.progress(ts, desc="blend")]
    pixels = torch.stack([torch.lerp(a[0], b[0], t) for t in ts])
    text = (f"{na} -> {nb} in {inp.steps} steps at {a.shape[-1]}x{a.shape[-1]}. Top: the means of the two latents are mixed, then "
            "decoded. Bottom: the pixels are mixed." + (f" With the Stack's {_active()} edit(s)." if _active() else ""))
    return {"text": text, "plots": [_picture(_strip(torch.stack(out), inp.steps), "blend of the latents, decoded"),
                                    _picture(_strip(pixels, inp.steps), "blend of the pixels")],
            "data": {"t": ts, "pictures": [na, nb]}}


# ---------------------------------------------------------------- latent_channels
class ChannelsIn(BaseModel):
    show: int = Field(4, ge=1, le=16, description="how many of the strongest channels to draw (1-16)")


@tool("latent_channels", G, "Latent channels",
      "Replace each latent channel by its mean, decode, and rank the channels by how much the picture changes.", ChannelsIn,
      long=True, kinds=("image_vae",))
def latent_channels(inp: ChannelsIn, ctx):
    r = V.current()
    z = V.latent_now(r)
    base = V.decode(z)[0][0].clamp(-1, 1)
    change, pics = [], []
    for c in ctx.progress(range(z.shape[1]), desc="latent channels"):
        flat = z.clone()
        flat[:, c] = z[:, c].mean()
        y = V.decode(flat)[0][0].clamp(-1, 1)
        change.append(_rms(y - base))
        pics.append(y)
    ranked = sorted(range(len(change)), key=lambda c: -change[c])
    top = ranked[:inp.show]
    bar = {"data": [{"type": "bar", "x": list(range(len(change))), "y": change}],
           "layout": {"title": {"text": "picture change without each channel", "font": {"size": 13}}, "margin": {"l": 56, "r": 12, "t": 40, "b": 44},
                      "xaxis": {"title": {"text": "latent channel"}}, "yaxis": {"title": {"text": "rms difference"}}, "height": 320}}
    text = (f"{len(change)} latent channels of {r.name}. Most needed: {', '.join(map(str, top))}. "
            f"Largest change {change[top[0]]:.4g} RMS, smallest {change[ranked[-1]]:.4g} (pixels run from -1 to 1).")
    return {"text": text, "plots": [bar, _picture(_strip(torch.stack([base] + [pics[c] for c in top])),
                                                  f"reconstruction, then without channel {', '.join(map(str, top))}")],
            "table": P.table(["channel", "rms difference"], [[c, round(change[c], 5)] for c in ranked]),
            "data": {"change": change, "ranked": ranked}}


# ---------------------------------------------------------------- image_vae_scan
class ScanIn(BaseModel):
    pass


@tool("image_vae_scan", G, "Image VAE scan",
      "Switch every block off and measure how much the reconstruction of the current picture changes.", ScanIn,
      long=True, kinds=("image_vae",))
def image_vae_scan(inp: ScanIn, ctx):
    r = V.current()
    units = SESSION.unet_units()
    used = [i for i, u in enumerate(units) if "res_out" in u["sites"]]
    last = V.latent_after()
    z = V.latent_now(r)
    base = V.decode(z)[0].clamp(-1, 1)
    values, dbs = [], []
    for i in ctx.progress(used, desc="image VAE scan"):
        off = [Intervention("bypass", i, "block_out", "all", {"part": "block"}, "image VAE scan")]
        # an encoder block changes the latent too
        y = V.decode(V.latent_now(r, extra=off) if i <= last else z, extra=off)[0].clamp(-1, 1)
        values.append(_rms(y - base))
        dbs.append(V.psnr(r.x, y))
    labels = [units[i]["label"] for i in used]
    ranked = sorted(range(len(used)), key=lambda k: -values[k])
    bar = {"data": [{"type": "bar", "x": labels, "y": values}],
           "layout": {"title": {"text": "picture change with one block off", "font": {"size": 13}}, "height": 340,
                      "xaxis": {"type": "category"}, "yaxis": {"title": {"text": "rms difference"}}}}
    k = ranked[0]
    text = (f"{len(used)} blocks of {r.name}. Largest change: {labels[k]} (rms {values[k]:.4g}, pixels run from -1 to 1). "
            f"{len(units) - len(used)} unit(s) without a resnet block were skipped.")
    if _active():
        text += f" Measured on top of the {_active()} active Stack edit(s)."
    return {"text": text, "plots": [bar],
            "table": P.table(["layer", "unit", "rms difference", "PSNR (dB)"],
                             [[used[k], labels[k], round(values[k], 5), round(dbs[k], 2)] for k in ranked]),
            "data": {"units": used, "labels": labels, "values": values, "psnr": dbs}}
