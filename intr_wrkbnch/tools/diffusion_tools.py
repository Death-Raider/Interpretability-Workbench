"""Tools for image UNets (docs/DIFFUSION.md): a seeded denoising run that can be looked at and edited.

denoise       final pictures, with and without the Stack
step_lens     the noisy picture and the predicted clean picture at a few steps
feature_maps  the strongest channels of one site of one unit at one step
block_scan    switch every unit off in each group of steps and measure how much the final picture changes

On a text-guided UNet they run under the prompt of the last run (without one: a default prompt).
"""
from __future__ import annotations

import math
import time
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from ..core import diffusion as D
from ..core import plots as P
from ..core import parts
from ..core.hooks import STACK, Intervention
from ..core.registry import tool
from ..core.session import SESSION

G = "Diffusion"
Scheduler = Literal["ddim", "ddpm"]

_SEED = Field(0, ge=0, le=2**63 - 1, description="seed of the starting noise; the same seed gives the same picture")
_STEPS = Field(20, ge=1, le=1000, description="number of denoising steps (1-1000); more steps is slower")
_SCHED = Field("ddim", description="ddim: no extra noise, works with few steps. ddpm: adds fresh noise each step, needs many steps")


def _active() -> int:
    return sum(i.enabled for i in STACK.stack)


def _sample(ctx, desc: str | None, **kw):
    """D.sample with a progress bar (desc=None: no bar of its own) and a readable out-of-memory error."""
    if desc:
        kw["progress"] = lambda it, *a, **k: ctx.progress(it, desc=desc)
    try:
        return D.sample(**kw)
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        torch.cuda.empty_cache()
        n = kw.get("n", 1)
        raise RuntimeError(f"out of GPU memory with {n} picture(s) at once: " +
                           ("lower n_images" if n > 1 else "free GPU memory or load the model on the CPU")) from e


def _prompted(run: D.Run) -> str:
    return "" if run.prompt is None else f' Prompt "{run.prompt}", guidance {run.guidance:g}.'


def _rms(a: torch.Tensor) -> float:
    return float(a.float().pow(2).mean().sqrt())


def _strip(imgs: torch.Tensor, cols: int = 8) -> torch.Tensor:
    """(n, C, H, W) in [-1, 1] -> one (C, ., .) picture, `cols` per row, with a thin white gap."""
    n, c, h, w = imgs.shape
    cols = min(cols, n)
    out = torch.ones(c, math.ceil(n / cols) * (h + 1) - 1, cols * (w + 1) - 1)
    for i in range(n):
        y, x = i // cols * (h + 1), i % cols * (w + 1)
        out[:, y:y + h, x:x + w] = imgs[i]
    return out


def _picture(img: torch.Tensor, title: str) -> dict:
    """A (C, H, W) picture in [-1, 1] as a plotly figure with hard pixel edges, as tall as the picture needs."""
    _, h, w = img.shape
    return {"data": [{"type": "image", "source": D.png_b64(D.to_uint8(img)), "zsmooth": False, "hoverinfo": "x+y"}],
            "layout": {"title": {"text": title, "font": {"size": 13}}, "margin": {"l": 8, "r": 8, "t": 34, "b": 8},
                       "xaxis": {"visible": False, "constrain": "domain"}, "yaxis": {"visible": False, "constrain": "domain"},
                       "height": round(42 + min(max(320 * h / w, 60), 380))}}


# ---------------------------------------------------------------- denoise
class DenoiseIn(BaseModel):
    seed: int = _SEED
    steps: int = _STEPS
    n_images: int = Field(1, ge=1, le=16, description="pictures made at once, in one batch (1-16); lower it if memory runs out")
    scheduler: Scheduler = _SCHED
    compare_stack: bool = Field(True, description="with an active Stack, also make the plain pictures from the same noise "
                                                  "and show the difference")


@tool("denoise", G, "Denoise", "Turn seeded noise into pictures; with a Stack, compare with the unedited model.", DenoiseIn,
      long=True, kinds=("unet",))
def denoise(inp: DenoiseIn, ctx):
    SESSION.require()
    t0 = time.time()
    edits = _active()
    kw = dict(seed=inp.seed, steps=inp.steps, n=inp.n_images, scheduler=inp.scheduler)
    same = parts.only_vae([i.describe() for i in STACK.stack if i.enabled])     # then the latents need no second run
    plain = _sample(ctx, "denoise (plain)", use_stack=False, **kw) if edits and inp.compare_stack and not same else None
    run = _sample(ctx, "denoise", use_stack=True, keep=True, **kw)      # last: the kept run is the one with the Stack
    if plain is None and edits and inp.compare_stack:
        plain = run
    run.plain = None if plain is None else plain.xs[-1]
    final = D.pictures(run.xs[-1])
    base = None if plain is None else D.pictures(plain.xs[-1], use_stack=False)
    plots = [_picture(_strip(final), f"with the Stack ({edits} edit{'s' * (edits != 1)})" if edits else "result")]
    text = f"{inp.n_images} picture(s), seed {inp.seed}, {inp.steps} {inp.scheduler} steps, {time.time() - t0:.1f} s."
    data = {"seed": inp.seed, "steps": inp.steps, "scheduler": inp.scheduler, "n_images": inp.n_images,
            "stack_edits": edits, "timesteps": run.timesteps}
    rows = None
    if plain is not None:
        diff = (final - base).abs()
        top = float(diff.max())
        plots += [_picture(_strip(base), "plain (no Stack)"),
                  _picture(_strip(diff / max(top, 1e-8) * 2 - 1), f"|difference| (brightest = {top:.3g})")]
        each = [_rms(final[i] - base[i]) for i in range(inp.n_images)]
        data["rms_difference"], data["rms_per_image"] = _rms(diff), each
        text += f" RMS difference from the plain pictures: {data['rms_difference']:.4g} (pixels run from -1 to 1)."
        rows = [[i, round(v, 5)] for i, v in enumerate(each)]
    elif edits:
        text += f" The Stack's {edits} edit(s) are on; compare_stack is off, so there is no plain picture."
    else:
        text += " No active Stack item: this is the plain model."
    res = {"text": text + _prompted(run), "plots": plots, "data": data}
    if rows:
        res["table"] = P.table(["image", "rms difference"], rows)
    return res


# ---------------------------------------------------------------- step_lens
class StepLensIn(BaseModel):
    seed: int = _SEED
    steps: int = _STEPS
    scheduler: Scheduler = _SCHED
    show: int = Field(8, ge=2, le=32, description="how many steps to show, evenly spaced, always with the first and the last (2-32)")


@tool("step_lens", G, "Step lens",
      "At a few steps: the noisy picture and the clean picture the model predicts from it.", StepLensIn,
      long=True, kinds=("unet",))
def step_lens(inp: StepLensIn, ctx):
    SESSION.require()
    edits = _active()
    kw = dict(seed=inp.seed, steps=inp.steps, n=1, scheduler=inp.scheduler)
    runs = {"with the Stack" if edits else "model": _sample(ctx, "step lens", use_stack=True, **kw)}
    if edits:
        runs["plain"] = _sample(ctx, "step lens (plain)", use_stack=False, **kw)
    first = next(iter(runs.values()))
    S = len(first.timesteps)
    picks = sorted({int(round(v)) for v in np.linspace(0, S - 1, min(inp.show, S))})
    plots, curves = [], {}
    for name, r in runs.items():
        tag = f", {name}" if edits else ""
        plots.append(_picture(_strip(D.pictures(r.xs[picks, 0], r.use_stack), len(picks)), f"x: noisy picture going into each step{tag}"))
        plots.append(_picture(_strip(D.pictures(r.x0s[picks, 0], r.use_stack), len(picks)), f"x0: predicted clean picture{tag}"))
        curves[name] = [_rms(r.x0s[s] - r.xs[-1]) for s in range(S)]
    line = P.lines(curves, x=list(range(S)), title="How far each prediction is from the final picture",
                   xlabel="step", ylabel="rms difference")
    rows = [[s, first.timesteps[s]] + [round(c[s], 5) for c in curves.values()] for s in picks]
    text = (f"Steps {', '.join(map(str, picks))} of {S} (left to right), seed {inp.seed}, {inp.scheduler}. "
            "Step 0 is the noisiest.")
    if first.prompt is not None:
        text += _prompted(first) + " Distances are between latents."
    return {"text": text, "plots": plots + [line],
            "table": P.table(["step", "t"] + [f"rms to final ({n})" for n in curves], rows),
            "data": {"steps_shown": picks, "timesteps": first.timesteps, "rms_to_final": curves}}


# ---------------------------------------------------------------- feature_maps
class MapsIn(BaseModel):
    layer: int = Field(0, description="unit number, as in the model view (0 = first; -1 = last)",
                       json_schema_extra={"choices": "layers"})
    site: Literal["block_out", "block_in", "res_out", "res_neurons", "attn_out", "attn_heads", "skip_in", "cross_out",
                  "ff_out"] = Field(
        "block_out", description="where in the unit to read. attn_* only on units with attention (cross_out and ff_out: "
                                 "text-guided UNets), skip_in only on up "
                                 "units; samplers have block_in and block_out only")
    step: int = Field(0, description="denoising step of the last run (0 = noisiest; -1 = the last). "
                                     "Without a run yet, one with the default settings is made first")
    k: int = Field(12, ge=1, le=64, description="how many channels to draw, strongest first (1-64)")
    use_stack: bool = Field(True, description="apply the Stack while reading")


def _maps_figure(maps: torch.Tensor, titles: list[str], main: str, cols: int = 4) -> dict:
    """A grid of heatmaps (k, H, W), one colour scale symmetric around 0."""
    k, h, w = maps.shape
    cols = min(cols, k)
    rows = math.ceil(k / cols)
    top = float(maps.abs().max()) or 1e-8
    data, notes = [], []
    layout = {"title": {"text": main, "font": {"size": 13}}, "margin": {"l": 8, "r": 8, "t": 50, "b": 8},
              "height": 60 + 170 * rows, "annotations": notes}
    for i in range(k):
        r, c = divmod(i, cols)
        x0, x1 = c / cols + .01, (c + 1) / cols - .01
        y0, y1 = 1 - (r + 1) / rows + .01, 1 - r / rows - .22 / rows
        n = "" if i == 0 else str(i + 1)
        data.append({"type": "heatmap", "z": maps[i].tolist(), "zmin": -top, "zmax": top, "colorscale": "RdBu",
                     "reversescale": True, "zsmooth": False, "showscale": i == 0, "colorbar": {"thickness": 8},
                     "xaxis": "x" + n, "yaxis": "y" + n,
                     "hovertemplate": "row %{y}, col %{x}<br>%{z:.4g}<extra></extra>"})
        layout["xaxis" + n] = {"domain": [x0, x1], "anchor": "y" + n, "visible": False, "constrain": "domain"}
        layout["yaxis" + n] = {"domain": [y0, y1], "anchor": "x" + n, "visible": False, "constrain": "domain",
                               "autorange": "reversed", "scaleanchor": "x" + n, "scaleratio": 1}
        notes.append({"text": titles[i], "xref": "paper", "yref": "paper", "x": (x0 + x1) / 2, "y": y1,
                      "yanchor": "bottom", "showarrow": False, "font": {"size": 10}})
    return {"data": data, "layout": layout}


@tool("feature_maps", G, "Feature maps",
      "The strongest channels of one site of one unit at one step, drawn as pictures.", MapsIn,
      long=True, kinds=("unet",))
def feature_maps(inp: MapsIn, ctx):
    SESSION.require()
    units = SESSION.unet_units()
    if not -len(units) <= inp.layer < len(units):
        raise ValueError(f"layer {inp.layer} out of range 0..{len(units) - 1}")
    layer = inp.layer % len(units)
    unit = units[layer]
    if inp.site not in unit["sites"]:
        raise ValueError(f"unit {layer} ({unit['label']}) has no site {inp.site}; it has: {', '.join(unit['sites'])}")
    if D.LAST is None:
        _sample(ctx, "denoise (no run yet)", use_stack=True, keep=True)
    S = len(D.LAST.timesteps)
    if not -S <= inp.step < S:
        raise ValueError(f"step {inp.step} out of range 0..{S - 1} (the last run has {S} steps)")
    step = inp.step % S
    x = D.features(step, [(layer, inp.site)], use_stack=inp.use_stack)[(layer, inp.site)].float()
    rms = x.flatten(1).pow(2).mean(1).sqrt()
    top = rms.topk(min(inp.k, len(rms))).indices.tolist()
    t = D.LAST.timesteps[step]
    fig = _maps_figure(x[top], [f"ch {c} · rms {float(rms[c]):.3g}" for c in top],
                       f"{unit['label']} {inp.site}, step {step} (t = {t})")
    rows = [[c, round(float(rms[c]), 5), round(float(x[c].mean()), 5), round(float(x[c].min()), 5),
             round(float(x[c].max()), 5)] for c in top]
    _, h, w = x.shape
    return {"text": f"Unit {layer} ({unit['label']}), {inp.site}, step {step} of {S}: {len(rms)} channels of {h}x{w}; "
                    f"the {len(top)} strongest by RMS are shown (red = positive, blue = negative, one scale for all).",
            "plots": [fig], "table": P.table(["channel", "rms", "mean", "min", "max"], rows),
            "data": {"layer": layer, "label": unit["label"], "site": inp.site, "step": step, "t": t,
                     "channels": top, "rms": rms.tolist()}}


# ---------------------------------------------------------------- block_scan
class ScanIn(BaseModel):
    seed: int = _SEED
    steps: int = _STEPS
    scheduler: Scheduler = _SCHED
    part: Literal["block", "attn", "skip"] = Field(
        "block", description="what is switched off: block = the unit's resnet and attention add nothing; attn = only its "
                             "attention; skip = the skip connection into an up unit is zeroed")
    step_groups: int = Field(4, ge=1, le=50, description="split the steps into this many groups and switch each unit off "
                                                         "in one group at a time (1-50, at most the number of steps)")


def _off(part: str, layer: int, steps: list[int]) -> Intervention:
    if part == "skip":
        return Intervention("zero", layer, "skip_in", "all", {}, "block scan", steps=steps)
    site = {"block": "block_out", "attn": "attn_out"}[part]
    return Intervention("bypass", layer, site, "all", {"part": part}, "block scan", steps=steps)


def _has(unit: dict, part: str) -> bool:
    return {"block": "res_out", "attn": "attn_out", "skip": "skip_in"}[part] in unit["sites"]


@tool("block_scan", G, "Block scan",
      "Switch every unit off in each group of steps and measure how much the final picture changes.", ScanIn,
      long=True, kinds=("unet",))
def block_scan(inp: ScanIn, ctx):
    SESSION.require()
    if inp.step_groups > inp.steps:
        raise ValueError(f"step_groups is {inp.step_groups} but there are only {inp.steps} steps")
    units = SESSION.unet_units()
    used = [i for i, u in enumerate(units) if _has(u, inp.part)]
    if not used:
        raise ValueError(f"no unit of this model has the part {inp.part!r}")
    groups = [g.tolist() for g in np.array_split(np.arange(inp.steps), inp.step_groups)]
    names = [str(g[0]) if len(g) == 1 else f"{g[0]}-{g[-1]}" for g in groups]
    kw = dict(seed=inp.seed, steps=inp.steps, n=1, scheduler=inp.scheduler, use_stack=True)
    run = _sample(ctx, "block scan: base run", **kw)
    base = run.xs[-1]
    values = [[0.0] * len(groups) for _ in used]
    cells = [(a, b) for a in range(len(used)) for b in range(len(groups))]
    t0 = time.time()
    for n, (a, b) in enumerate(ctx.progress(cells, desc="block scan")):
        values[a][b] = _rms(_sample(ctx, None, extra=[_off(inp.part, used[a], groups[b])], **kw).xs[-1] - base)
        if n == 0:
            ctx.log(f"{len(cells)} cells, about {(time.time() - t0) * len(cells):.0f} s in all")
    labels = [units[i]["label"] for i in used]
    ranked = sorted(cells, key=lambda c: -values[c[0]][c[1]])
    rows = [[used[a], labels[a], units[used[a]]["type"], names[b], round(values[a][b], 5)] for a, b in ranked[:20]]
    fig = P.heatmap(values, x=names, y=labels, title=f"Change of the final picture when one {inp.part} is off",
                    xlabel="steps with it off", ylabel="unit", height=max(320, 90 + 18 * len(used)))
    fig["layout"]["xaxis"]["type"] = "category"
    fig["layout"]["yaxis"].update(type="category", autorange="reversed")
    a, b = ranked[0]
    skipped = len(units) - len(used)
    edits = _active()
    text = (f"{len(used)} units x {len(groups)} step groups, seed {inp.seed}, {inp.steps} {inp.scheduler} steps. "
            f"Largest change: {labels[a]} in steps {names[b]} (rms {values[a][b]:.4g}, " +
            ("pixels run from -1 to 1)." if run.prompt is None else f"between latents).{_prompted(run)}"))
    if skipped:
        text += f" {skipped} unit(s) have no {inp.part} part and were skipped."
    if edits:
        text += f" Measured on top of the {edits} active Stack edit(s)."
    return {"text": text, "plots": [fig], "table": P.table(["layer", "unit", "type", "steps", "rms difference"], rows),
            "data": {"scan": {"units": used, "groups": groups, "values": values},
                     "part": inp.part, "labels": labels, "skipped": skipped}}
