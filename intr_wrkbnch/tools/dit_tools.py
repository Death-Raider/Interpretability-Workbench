"""Tools for text-to-image and text-to-video transformers (docs/PLAN_1.4.md, 1.5): a seeded run that can be looked at and
edited.

text_to_image   a picture from a prompt, with and without the Stack
text_to_video   a video from a prompt, with and without the Stack
frame_maps      video: which latent frame looks at which
dit_step_lens   the picture the model is heading for at chosen steps
word_maps       where the picture looks at each token of the prompt
dit_block_scan  switch blocks off in parts of the run and measure how much the picture changes

text_to_image, dit_step_lens and word_maps also work on text-guided image UNets (kind "unet", SESSION.is_text); there a
"block" is a unit and a "token" of word_maps is a word of the prompt.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from ..core import diffusion as D
from ..core import dit, text_unet
from ..core import lora as LR
from ..core import plots as P
from ..core import parts
from ..core.hooks import STACK, Intervention
from ..core.registry import tool
from ..core.session import SESSION
from .diffusion_tools import _maps_figure, _picture, _rms, _sample, _strip
from .stack import parse_layers, parse_steps

G = "Text to image"
GV = "Text to video"
PROMPT = "a red apple on a wooden table"
PARTS = ("early", "middle", "late")

_PROMPT = Field(PROMPT, description="what the picture should show")
_NEGATIVE = Field("", description="what it should not show; only used when guidance is above 1")
_SIZE = Field(256, ge=256, le=512, multiple_of=64, description="side of the square picture in pixels: 256, 320, 384, 448 or "
                                                               "512; larger is slower")
_GUIDANCE = Field(4.0, ge=0, le=20, description="how strongly the prompt steers; above 1 every step calls the model twice")
_SEED = Field(0, ge=0, le=2**63 - 1, description="seed of the starting noise; the same seed gives the same picture")
_LAST_PROMPT = Field("", description="blank = use the last picture or video (one is made if there is none); with a prompt, "
                                     "make a new one first (256 px; pictures 12 steps, videos 8 steps and the model's "
                                     "own frame count)")


def _active() -> int:
    return sum(i.enabled for i in STACK.stack)


def _own(inp: BaseModel, name: str):
    """The field's value when the caller gave one, else None: the model's own default."""
    return getattr(inp, name) if name in inp.model_fields_set else None


def _unet() -> bool:
    return SESSION.kind == "unet"


def _decode(latent: torch.Tensor, use_stack: bool = True) -> torch.Tensor:
    if _unet():
        return D.pictures(latent[None], use_stack)[0]
    return dit.decode(latent, use_stack).clamp(-1, 1)


def _view(run: D.Run) -> SimpleNamespace:
    """A text UNet's run with the fields of a dit.Run that the tools here read (picture 0; tokens = the words)."""
    return SimpleNamespace(prompt=run.prompt, seed=run.seed, steps=len(run.timesteps), guidance=run.guidance,
                           timesteps=run.timesteps, xs=run.xs[:, 0], x0s=run.x0s[:, 0], tokens=run.words, edits=run.edits,
                           frames=None)


def _video(step: int = -1, which: str = "x") -> torch.Tensor:
    """A video of the kept run, (frames, 3, H, W) in [-1, 1] (decoded once, then cached)."""
    return torch.from_numpy(dit.video(step, which)).permute(0, 3, 1, 2).float() / 127.5 - 1


def _frames(videos: list[torch.Tensor], title: str, rows: list[str] | None = None) -> dict:
    """One strip of frames per video, at most 9 frames shown, each labelled with its number."""
    n, _, h, w = videos[0].shape
    picks = sorted({int(round(v)) for v in np.linspace(0, n - 1, min(9, n))})
    fig = _picture(_strip(torch.cat([v[picks] for v in videos]), len(picks)), title)
    notes = [{"text": f"frame {t}", "x": i * (w + 1) + w / 2, "y": 0, "xref": "x", "yref": "paper", "yanchor": "top",
              "showarrow": False, "font": {"size": 10}} for i, t in enumerate(picks)]
    notes += [{"text": label, "x": 0, "y": r * (h + 1) + h / 2, "xref": "paper", "yref": "y", "xanchor": "right",
               "showarrow": False, "font": {"size": 10}} for r, label in enumerate(rows or [])]
    fig["layout"].update(annotations=notes, height=70 + 100 * len(videos))
    fig["layout"]["margin"].update(b=24, l=58 if rows else 8)
    return fig


def _run(prompt: str, seed: int, ctx) -> dit.Run:
    """The last run, or a new kept one when a prompt is given or there is none."""
    SESSION.require()
    if _unet():
        if prompt.strip() or D.LAST is None:
            _sample(ctx, "denoising", prompt=prompt.strip() or text_unet.PROMPT, seed=seed, steps=text_unet.STEPS, keep=True,
                    guidance=text_unet.GUIDANCE, size=D.native_size())
        return _view(D.LAST)
    if prompt.strip() or dit.LAST is None:
        return dit.sample(prompt.strip() or PROMPT, size=256, steps=None if dit.family().video else 12, seed=seed, keep=True,
                          progress=ctx.progress)
    return dit.current()


def _about(run: dit.Run) -> str:
    n = len(run.edits)
    return f'"{run.prompt}", seed {run.seed}, {run.steps} steps' + (f", made with {n} Stack edit{'s' * (n != 1)}" if n else "")


def _pick_steps(text: str, run: dit.Run, show: int) -> list[int]:
    """The steps written in `text`, or `show` of them spread over the run."""
    picks = parse_steps(text)
    if picks is None:
        return sorted({int(round(v)) for v in np.linspace(0, run.steps - 1, min(show, run.steps))})
    if picks[-1] >= run.steps:
        raise ValueError(f"step {picks[-1]} out of range 0..{run.steps - 1} (the run has {run.steps} steps)")
    return picks


# ---------------------------------------------------------------- text_to_image
class TextToImageIn(BaseModel):
    prompt: str = _PROMPT
    negative: str = _NEGATIVE
    size: int = _SIZE
    steps: int = Field(12, ge=1, le=100, description="number of denoising steps (1-100); more steps is slower")
    guidance: float = _GUIDANCE
    seed: int = _SEED
    compare_stack: bool = Field(True, description="with an active Stack, also make the plain picture from the same noise and "
                                                  "show the difference")


@tool("text_to_image", G, "Text to image", "Make a picture from a prompt; with a Stack, compare with the unedited model.",
      TextToImageIn, long=True, kinds=("dit", "unet"), video=False, text=True)
def text_to_image(inp: TextToImageIn, ctx):
    SESSION.require()
    edits = _active()
    if _unet():                                   # not given: the model's own size, steps and guidance
        t0 = time.time()
        inp.size = _own(inp, "size") or D.native_size()
        inp.steps = _own(inp, "steps") or text_unet.STEPS
        inp.guidance = text_unet.GUIDANCE if _own(inp, "guidance") is None else inp.guidance
        kw = dict(prompt=inp.prompt, negative=inp.negative, size=inp.size, steps=inp.steps, guidance=inp.guidance, seed=inp.seed)
        same = parts.only_vae([i.describe() for i in STACK.stack if i.enabled])     # then the latents need no second run
        other = _sample(ctx, "without the Stack", use_stack=False, **kw) if edits and inp.compare_stack and not same else None
        run = _sample(ctx, "denoising", keep=True, **kw)            # last: the kept run is the one with the Stack
        if other is None and edits and inp.compare_stack:
            other = run
        run.plain = None if other is None else other.xs[-1]
        latent, plain_latent = run.xs[-1][0], None if other is None else other.xs[-1][0]
        seconds = round(time.time() - t0, 1)
    else:
        run = dit.sample(inp.prompt, inp.negative, inp.size, _own(inp, "steps"), _own(inp, "guidance"), inp.seed, keep=True,
                         plain=inp.compare_stack, progress=ctx.progress)
        inp.steps, inp.guidance = run.steps, run.guidance
        latent, plain_latent, seconds = run.xs[-1], run.plain, run.seconds
    final = _decode(latent)
    text = f"{inp.size} px, seed {inp.seed}, {inp.steps} steps, guidance {inp.guidance:g}, {seconds:.1f} s."
    data = {"prompt": inp.prompt, "negative": inp.negative, "size": inp.size, "steps": inp.steps, "guidance": inp.guidance,
            "seed": inp.seed, "stack_edits": edits, "seconds": seconds}
    if plain_latent is None:
        plots = [_picture(final, f"with the Stack ({edits} edit{'s' * (edits != 1)})" if edits else "result")]
        if edits:
            text += f" The Stack's {edits} edit(s) are on; compare_stack is off, so there is no plain picture."
        else:
            on = [k for k, _ in LR.effective_key()] if _unet() else []
            text += f" No active Stack item; LoRA(s) {on} on." if on else " No active Stack item: this is the plain model."
    else:
        plain = _decode(plain_latent, use_stack=False)
        diff = (final - plain).abs()
        top = float(diff.max())
        plots = [_picture(_strip(torch.stack([plain, final])), f"plain (left) and with the Stack (right, {edits} edit(s))"),
                 _picture(diff / max(top, 1e-8) * 2 - 1, f"|difference| (brightest = {top:.3g})")]
        data["rms_difference"] = _rms(diff)
        text += f" RMS difference from the plain picture: {data['rms_difference']:.4g} (pixels run from -1 to 1)."
    return {"text": text, "plots": plots, "data": data}


# ---------------------------------------------------------------- text_to_video
class TextToVideoIn(BaseModel):
    prompt: str = Field("A red fox walks through fresh snow, daylight", description="what the video should show")
    size: int = Field(256, ge=256, le=512, multiple_of=32, description="side of the square frames in pixels, a multiple of 32; "
                                                                       "larger is slower")
    frames: int = Field(0, ge=0, le=64, description="frames of the video at 24 per second, 0 = the model's own. LTX 2.5: 17, "
                                                    "or 9, 25, 33, 41, 49; MiniMax H3: 22, or 39, 56. More is slower")
    steps: int = Field(8, ge=1, le=100, description="number of denoising steps (1-100); the model is made for 8")
    seed: int = _SEED
    compare_stack: bool = Field(True, description="with an active Stack, also make the plain video from the same noise and "
                                                  "show the difference")


@tool("text_to_video", GV, "Text to video", "Make a short video from a prompt; with a Stack, compare with the unedited model.",
      TextToVideoIn, long=True, kinds=("dit",), video=True)
def text_to_video(inp: TextToVideoIn, ctx):
    SESSION.require()
    edits = _active()
    run = dit.sample(inp.prompt, size=inp.size, steps=_own(inp, "steps"), seed=inp.seed, keep=True, plain=inp.compare_stack,
                     frames=_own(inp, "frames") or None, progress=ctx.progress)
    inp.frames, inp.steps = run.frames, run.steps
    final = _video()
    text = (f"{inp.size} px, {run.frames} frames at {run.fps:g} per second, seed {inp.seed}, {run.steps} steps, "
            f"{run.seconds:.1f} s.")
    data = {"prompt": inp.prompt, "size": inp.size, "frames": run.frames, "fps": run.fps, "steps": run.steps,
            "seed": inp.seed, "stack_edits": edits, "seconds": run.seconds}
    table = None
    if run.plain is None:
        plots = [_frames([final], f"with the Stack ({edits} edit{'s' * (edits != 1)})" if edits else "result")]
        if edits:
            text += f" The Stack's {edits} edit(s) are on; compare_stack is off, so there is no plain video."
        else:
            text += " No active Stack item: this is the plain model."
    else:
        plain = _video(-1, "plain")
        diff = (final - plain).abs()
        top = float(diff.max())
        each = [_rms(d) for d in diff]
        plots = [_frames([plain, final], f"plain (top) and with the Stack (bottom, {edits} edit(s))", ["plain", "Stack"]),
                 _frames([diff / max(top, 1e-8) * 2 - 1], f"|difference| (brightest = {top:.3g})"),
                 P.lines({"rms": each}, x=list(range(run.frames)), title="Difference from the plain video, frame by frame",
                         xlabel="frame", ylabel="rms difference")]
        data["rms_difference"], data["rms_per_frame"] = _rms(diff), each
        table = P.table(["frame", "rms difference"], [[t, round(v, 5)] for t, v in enumerate(each)])
        text += f" RMS difference from the plain video: {data['rms_difference']:.4g} (pixels run from -1 to 1)."
    res = {"text": text, "plots": plots, "data": data}
    if table:
        res["table"] = table
    return res


# ---------------------------------------------------------------- frame_maps
class FrameMapsIn(BaseModel):
    prompt: str = _LAST_PROMPT
    seed: int = _SEED
    blocks: str = Field("", description="blocks to show, e.g. 0-47 or 8-20; blank = all")
    at: str = Field("", description="steps to average over, e.g. 4 or 2-6; blank = 3 spread over the run. One model "
                                    "call per step")


@tool("frame_maps", GV, "Frame maps", "Which latent frame looks at which, block by block (self-attention).", FrameMapsIn,
      long=True, kinds=("dit",), video=True)
def frame_maps(inp: FrameMapsIn, ctx):
    run = _run(inp.prompt, inp.seed, ctx)
    blocks = sorted(set(parse_layers(inp.blocks)))
    steps = _pick_steps(inp.at, run, 3)
    maps = torch.stack([dit.frame_attention(s, blocks) for s in ctx.progress(steps, desc="frame maps")]).mean(0)
    n = run.grid[0]
    labels = [f"latent {k}" for k in range(n)]
    mean = P.heatmap(maps.mean(0).tolist(), x=labels, y=labels, title="Mean over the blocks: the row looks at the column",
                     xlabel="looked at", height=320)
    pairs = [f"{a} to {b}" for a in range(n) for b in range(n)]
    per = P.heatmap(maps.flatten(1).tolist(), x=pairs, y=[f"block {l}" for l in blocks],
                    title="Per block: attention of one latent frame on another", xlabel="from latent frame, to latent frame",
                    height=max(320, 90 + 16 * len(blocks)))
    for fig in (mean, per):
        fig["layout"]["xaxis"]["type"] = "category"
        fig["layout"]["yaxis"] = {"type": "category", "autorange": "reversed"}
        for trace in fig["data"]:                             # weights are not negative
            trace.update(zmin=0, zmax=float(maps.max()), colorscale="Viridis", reversescale=False)
            trace.pop("zmid", None)
    own = maps.diagonal(dim1=1, dim2=2).mean(1)
    first = maps[:, 1:, 0].mean(1) if n > 1 else own
    rows = [[l, round(float(a) * 100, 2), round(float(b) * 100, 2)] for l, a, b in zip(blocks, own, first)]
    text = (f"{len(blocks)} block(s), steps {', '.join(map(str, steps))}, {n} latent frames ({dit.family().latent_note}). "
            f"{_about(run)}. Each row of a map sums to 100%.")
    return {"text": text, "plots": [_frames([_video()], "the video"), mean, per],
            "table": P.table(["block", "on its own latent frame (%)", "later frames on the first (%)"], rows),
            "data": {"blocks": blocks, "steps": steps, "latent_frames": n, "maps": maps.tolist()}}


# ---------------------------------------------------------------- dit_step_lens
class StepLensIn(BaseModel):
    prompt: str = _LAST_PROMPT
    seed: int = _SEED
    at: str = Field("", description="steps to show, e.g. 0,3,8-11 (0 = noisiest); blank = 6 spread over the run")


@tool("dit_step_lens", G, "Step lens (text to image)",
      "At chosen steps: the clean picture or video the model predicts, and how far it is from the final one.", StepLensIn,
      long=True, kinds=("dit", "unet"), text=True)
def dit_step_lens(inp: StepLensIn, ctx):
    run = _run(inp.prompt, inp.seed, ctx)
    picks = _pick_steps(inp.at, run, 6)
    if run.frames is None:
        pictures = torch.stack([_decode(run.x0s[s]) for s in ctx.progress(picks, desc="decode")])
        shown, what = _picture(_strip(pictures, len(picks)), "predicted clean picture"), "picture"
    else:
        videos = [_video(s, "x0") for s in ctx.progress(picks, desc="decode")]
        shown, what = _frames(videos, "predicted clean video", [f"step {s}" for s in picks]), "video"
    far = [_rms(x - run.xs[-1]) for x in run.x0s]
    rows = [[s, round(run.timesteps[s], 2), round(far[s], 5)] for s in picks]
    line = P.lines({"rms": far}, x=list(range(run.steps)), title="How far each prediction is from the final latent",
                   xlabel="step", ylabel="rms difference")
    order = "left to right" if what == "picture" else "one strip per step, top to bottom"
    text = (f"Predicted clean {what} at steps {', '.join(map(str, picks))} of {run.steps} ({order}; 0 is the noisiest). "
            f"{_about(run)}. Distances are between latents.")
    return {"text": text, "plots": [shown, line],
            "table": P.table(["step", "t", "rms to final"], rows),
            "data": {"steps_shown": picks, "rms_to_final": far}}


# ---------------------------------------------------------------- word_maps
class WordMapsIn(BaseModel):
    prompt: str = _LAST_PROMPT
    seed: int = _SEED
    words: str = Field("", description="prompt tokens to map: numbers, ranges or the word itself, e.g. apple,3,5-7; "
                                       "blank = all")
    blocks: str = Field("", description="blocks to average over, e.g. 0-31 or 8-20; blank = all")
    at: str = Field("", description="steps to average over, e.g. 4 or 2-8; blank = 3 spread over the run. One model "
                                    "call per step")


def _pick_tokens(text: str, tokens: list[str]) -> list[int]:
    out = []
    for item in (p.strip() for p in text.split(",")):
        if not item:
            continue
        a, _, b = item.partition("-")
        if a.isdigit() and (not b or b.isdigit()):
            got = list(range(int(a), int(b or a) + 1))
            if not got or got[-1] >= len(tokens):
                raise ValueError(f"words {item}: the prompt tokens are 0..{len(tokens) - 1}")
        else:
            got = [i for i, t in enumerate(tokens) if t.strip().lower() == item.lower()]
            if not got:
                raise ValueError(f"no token {item!r} in the prompt; its tokens are: " +
                                 ", ".join(f"{i}={t.strip()!r}" for i, t in enumerate(tokens)))
        out += got
    return list(dict.fromkeys(out)) or list(range(len(tokens)))


@tool("word_maps", G, "Word maps", "Where the picture or video looks at each token of the prompt, over chosen blocks and steps.",
      WordMapsIn, long=True, kinds=("dit", "unet"), text=True)
def word_maps(inp: WordMapsIn, ctx):
    run = _run(inp.prompt, inp.seed, ctx)
    tokens = _pick_tokens(inp.words, run.tokens)
    blocks = sorted(set(parse_layers(inp.blocks)))
    if _unet():                                             # only units with cross-attention look at the prompt
        if not run.tokens:
            raise ValueError("the prompt has no words")
        blocks = [l for l in blocks if "cross_out" in SESSION.layers[l].meta["sites"]]
        if not blocks:
            have = [i for i, u in enumerate(SESSION.unet_units()) if "cross_out" in u["sites"]]
            raise ValueError(f"none of these units has cross-attention; these do: {', '.join(map(str, have))}")
    steps = _pick_steps(inp.at, run, 3)
    # kept per block, to see which block looks at a token most
    got = [D.word_attention(s, blocks, tokens) if _unet() else
           dit.attention(s, blocks, tokens, per_block=True)["maps"] for s in ctx.progress(steps, desc="word maps")]
    per_block = torch.stack(got).mean(0)
    maps = per_block.mean(0)
    share = maps.flatten(1).mean(1)
    strongest = [blocks[i] for i in per_block.flatten(2).mean(2).argmax(0).tolist()]
    names = [run.tokens[t].strip() or repr(run.tokens[t]) for t in tokens]
    what = "picture" if run.frames is None else "video"
    # a video's latent frames side by side, a dark column between them
    flat = maps if run.frames is None else \
        torch.cat([torch.nn.functional.pad(maps, (0, 1))[:, f] for f in range(maps.shape[1])], 2)[:, :, :-1]
    fig = _maps_figure(flat, [f"{t} {n} · {float(v):.1%}" for t, n, v in zip(tokens, names, share)],
                       f"where the {what} looks at each token" + (", latent frames left to right" if run.frames else ""),
                       cols=4 if run.frames is None else 2)
    for trace, m in zip(fig["data"], flat):               # weights are not negative, and one busy token would hide the rest
        trace.update(zmin=0, zmax=float(m.quantile(.98)) or 1e-8, colorscale="Viridis", reversescale=False, showscale=False)
    rows = [[t, n, round(float(v) * 100, 2), b] for t, n, v, b in zip(tokens, names, share, strongest)]
    token, block = ("word", "unit") if _unet() else ("token", "block")
    text = (f"{len(tokens)} {token}(s), {len(blocks)} {block}(s), steps {', '.join(map(str, steps))}. {_about(run)}. Each map has "
            "its own colour scale, capped at its 98th percentile so single odd patches do not hide the rest; the share says how much of the attention goes to that token. Attention shows where "
            "information could come from, not that it caused anything: switch a block off or edit it to test that.")
    first = _picture(_decode(run.xs[-1]), "the picture") if run.frames is None else _frames([_video()], "the video")
    return {"text": text, "plots": [first, fig],
            "table": P.table(["token", "word", "share of attention (%)", "strongest block"], rows),
            "data": {"tokens": tokens, "words": names, "blocks": blocks, "steps": steps, "share": share.tolist(),
                     "strongest": strongest, "maps": maps.tolist()}}


# ---------------------------------------------------------------- dit_block_scan
class ScanIn(BaseModel):
    prompt: str = _PROMPT
    negative: str = _NEGATIVE
    size: int = _SIZE
    steps: int = Field(8, ge=3, le=100, description="number of denoising steps (3-100), split into early, middle and late")
    guidance: float = _GUIDANCE
    seed: int = _SEED
    part: Literal["block", "attn", "mlp"] = Field("block", description="what is switched off: block = the whole block passes its "
                                                                       "input on; attn / mlp = that part adds nothing")
    stride: int = Field(4, ge=1, le=100, description="test every n-th block, from block 0 (1 = all, 4 times slower than 4)")
    confirm: bool = Field(False, description="False = only an ESTIMATE of the time (it makes one picture to time it). "
                                             "Tick to scan.")


@tool("dit_block_scan", G, "Block scan (image and video)",
      "Switch blocks off in the early, middle or late steps and measure how much the picture changes.", ScanIn,
      long=True, kinds=("dit",))
def dit_block_scan(inp: ScanIn, ctx):
    SESSION.require()
    if "guidance" not in inp.model_fields_set or dit.family().video:       # a video model here is distilled: no guidance
        inp.guidance = dit.family().guidance
    used = list(range(0, SESSION.n_layers, inp.stride))
    groups = [g.tolist() for g in np.array_split(np.arange(inp.steps), 3)]
    names = [f"{p} ({g[0]}-{g[-1]})" if len(g) > 1 else f"{p} ({g[0]})" for p, g in zip(PARTS, groups)]
    cells = [(a, b) for a in range(len(used)) for b in range(len(groups))]
    kw = dict(prompt=inp.prompt, negative=inp.negative, size=inp.size, steps=inp.steps, guidance=inp.guidance, seed=inp.seed)
    dit.encode([inp.prompt] + ([inp.negative] if inp.guidance > 1 else []))   # so the timed run is sampling only
    t0 = time.time()
    base = dit.sample(**kw, progress=ctx.progress).xs[-1]
    seconds = (time.time() - t0) * len(cells)
    what = "videos" if dit.family().video else "pictures"
    plan = f"{len(used)} blocks x {len(groups)} parts of the run = {len(cells)} {what}"
    if not inp.confirm:
        about = f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"
        return {"text": f"ESTIMATE (nothing scanned; tick confirm to run): {plan}, about {about}.",
                "data": {"pictures": len(cells), "seconds": round(seconds, 1), "blocks": used}}
    ctx.log(f"{plan}, about {seconds:.0f} s")
    values = [[0.0] * len(groups) for _ in used]
    for a, b in ctx.progress(cells, desc="block scan"):
        off = Intervention("bypass", used[a], STACK.BYPASS_SITE[inp.part], "all", {"part": inp.part}, "block scan", steps=groups[b])
        values[a][b] = _rms(dit.sample(**kw, extra=[off]).xs[-1] - base)
    labels = [f"block {l}" for l in used]
    ranked = sorted(cells, key=lambda c: -values[c[0]][c[1]])
    fig = P.heatmap(values, x=names, y=labels, title=f"Change of the final latent when one {inp.part} is off",
                    xlabel="steps with it off", height=max(320, 90 + 18 * len(used)))
    fig["layout"]["xaxis"]["type"] = "category"
    fig["layout"]["yaxis"] = {"type": "category", "autorange": "reversed"}
    a, b = ranked[0]
    text = (f"{plan}, {inp.part} off, seed {inp.seed}, {inp.steps} steps. Largest change: {labels[a]}, {names[b]} "
            f"(rms {values[a][b]:.4g}; the latent itself has rms {_rms(base):.3g}).")
    if _active():
        text += f" Measured on top of the {_active()} active Stack edit(s)."
    return {"text": text, "plots": [fig],
            "table": P.table(["block", "part of the run", "rms difference"],
                             [[used[a], names[b], round(values[a][b], 5)] for a, b in ranked]),
            "data": {"scan": {"blocks": used, "groups": groups, "values": values}, "part": inp.part}}
