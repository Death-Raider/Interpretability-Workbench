"""Tools for text-to-image transformers (docs/PLAN_1.4.md): a seeded run that can be looked at and edited.

text_to_image   a picture from a prompt, with and without the Stack
dit_step_lens   the picture the model is heading for at chosen steps
word_maps       where the picture looks at each token of the prompt
dit_block_scan  switch blocks off in parts of the run and measure how much the picture changes
"""
from __future__ import annotations

import time
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, Field

from ..core import dit
from ..core import plots as P
from ..core.hooks import STACK, Intervention
from ..core.registry import tool
from ..core.session import SESSION
from .diffusion_tools import _maps_figure, _picture, _rms, _strip
from .stack import parse_layers, parse_steps

G = "Text to image"
PROMPT = "a red apple on a wooden table"
PARTS = ("early", "middle", "late")

_PROMPT = Field(PROMPT, description="what the picture should show")
_NEGATIVE = Field("", description="what it should not show; only used when guidance is above 1")
_SIZE = Field(256, ge=256, le=512, multiple_of=64, description="side of the square picture in pixels: 256, 320, 384, 448 or "
                                                               "512; larger is slower")
_GUIDANCE = Field(4.0, ge=0, le=20, description="how strongly the prompt steers; above 1 every step calls the model twice")
_SEED = Field(0, ge=0, le=2**63 - 1, description="seed of the starting noise; the same seed gives the same picture")
_LAST_PROMPT = Field("", description="blank = use the last picture (one is made if there is none); with a prompt, make a new "
                                     "one first (256 px, 12 steps)")


def _active() -> int:
    return sum(i.enabled for i in STACK.stack)


def _own(inp: BaseModel, name: str):
    """The field's value when the caller gave one, else None: the model's own default."""
    return getattr(inp, name) if name in inp.model_fields_set else None


def _decode(latent: torch.Tensor) -> torch.Tensor:
    return dit.decode(latent).clamp(-1, 1)


def _run(prompt: str, seed: int, ctx) -> dit.Run:
    """The last run, or a new kept one when a prompt is given or there is none."""
    SESSION.require()
    if prompt.strip() or dit.LAST is None:
        return dit.sample(prompt.strip() or PROMPT, size=256, steps=12, seed=seed, keep=True,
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
      TextToImageIn, long=True, kinds=("dit",))
def text_to_image(inp: TextToImageIn, ctx):
    SESSION.require()
    edits = _active()
    run = dit.sample(inp.prompt, inp.negative, inp.size, _own(inp, "steps"), _own(inp, "guidance"), inp.seed, keep=True,
                     plain=inp.compare_stack, progress=ctx.progress)
    inp.steps, inp.guidance = run.steps, run.guidance
    final = _decode(run.xs[-1])
    text = f"{inp.size} px, seed {inp.seed}, {inp.steps} steps, guidance {inp.guidance:g}, {run.seconds:.1f} s."
    data = {"prompt": inp.prompt, "negative": inp.negative, "size": inp.size, "steps": inp.steps, "guidance": inp.guidance,
            "seed": inp.seed, "stack_edits": edits, "seconds": run.seconds}
    if run.plain is None:
        plots = [_picture(final, f"with the Stack ({edits} edit{'s' * (edits != 1)})" if edits else "result")]
        if edits:
            text += f" The Stack's {edits} edit(s) are on; compare_stack is off, so there is no plain picture."
        else:
            text += " No active Stack item: this is the plain model."
    else:
        plain = _decode(run.plain)
        diff = (final - plain).abs()
        top = float(diff.max())
        plots = [_picture(_strip(torch.stack([plain, final])), f"plain (left) and with the Stack (right, {edits} edit(s))"),
                 _picture(diff / max(top, 1e-8) * 2 - 1, f"|difference| (brightest = {top:.3g})")]
        data["rms_difference"] = _rms(diff)
        text += f" RMS difference from the plain picture: {data['rms_difference']:.4g} (pixels run from -1 to 1)."
    return {"text": text, "plots": plots, "data": data}


# ---------------------------------------------------------------- dit_step_lens
class StepLensIn(BaseModel):
    prompt: str = _LAST_PROMPT
    seed: int = _SEED
    at: str = Field("", description="steps to show, e.g. 0,3,8-11 (0 = noisiest); blank = 6 spread over the run")


@tool("dit_step_lens", G, "Step lens (text to image)",
      "At chosen steps: the clean picture the model predicts, and how far it is from the final one.", StepLensIn,
      long=True, kinds=("dit",))
def dit_step_lens(inp: StepLensIn, ctx):
    run = _run(inp.prompt, inp.seed, ctx)
    picks = _pick_steps(inp.at, run, 6)
    pictures = torch.stack([_decode(run.x0s[s]) for s in ctx.progress(picks, desc="decode")])
    far = [_rms(x - run.xs[-1]) for x in run.x0s]
    rows = [[s, round(run.timesteps[s], 2), round(far[s], 5)] for s in picks]
    line = P.lines({"rms": far}, x=list(range(run.steps)), title="How far each prediction is from the final latent",
                   xlabel="step", ylabel="rms difference")
    text = (f"Predicted clean picture at steps {', '.join(map(str, picks))} of {run.steps} (left to right; 0 is the noisiest). "
            f"{_about(run)}. Distances are between latents.")
    return {"text": text, "plots": [_picture(_strip(pictures, len(picks)), "predicted clean picture"), line],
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


@tool("word_maps", G, "Word maps", "Where the picture looks at each token of the prompt, over chosen blocks and steps.",
      WordMapsIn, long=True, kinds=("dit",))
def word_maps(inp: WordMapsIn, ctx):
    run = _run(inp.prompt, inp.seed, ctx)
    tokens = _pick_tokens(inp.words, run.tokens)
    blocks = sorted(set(parse_layers(inp.blocks)))
    steps = _pick_steps(inp.at, run, 3)
    # kept per block, to see which block looks at a token most
    got = [dit.attention(s, blocks, tokens, per_block=True)["maps"] for s in ctx.progress(steps, desc="word maps")]
    per_block = torch.stack(got).mean(0)
    maps = per_block.mean(0)
    share = maps.mean((1, 2))
    strongest = [blocks[i] for i in per_block.mean((2, 3)).argmax(0).tolist()]
    names = [run.tokens[t].strip() or repr(run.tokens[t]) for t in tokens]
    fig = _maps_figure(maps, [f"{t} {n} · {float(v):.1%}" for t, n, v in zip(tokens, names, share)],
                       "where the picture looks at each token")
    for trace, m in zip(fig["data"], maps):               # weights are not negative, and one busy token would hide the rest
        trace.update(zmin=0, zmax=float(m.quantile(.98)) or 1e-8, colorscale="Viridis", reversescale=False, showscale=False)
    rows = [[t, n, round(float(v) * 100, 2), b] for t, n, v, b in zip(tokens, names, share, strongest)]
    text = (f"{len(tokens)} token(s), {len(blocks)} block(s), steps {', '.join(map(str, steps))}. {_about(run)}. Each map has "
            "its own colour scale, capped at its 98th percentile so single odd patches do not hide the rest; the share says how much of the picture's attention goes to that token. Attention shows where "
            "information could come from, not that it caused anything: switch a block off or edit it to test that.")
    return {"text": text, "plots": [_picture(_decode(run.xs[-1]), "the picture"), fig],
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


@tool("dit_block_scan", G, "Block scan (text to image)",
      "Switch blocks off in the early, middle or late steps and measure how much the picture changes.", ScanIn,
      long=True, kinds=("dit",))
def dit_block_scan(inp: ScanIn, ctx):
    SESSION.require()
    if "guidance" not in inp.model_fields_set:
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
    plan = f"{len(used)} blocks x {len(groups)} parts of the run = {len(cells)} pictures"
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
